"""Measure current NeuSim's power model on the same shared synthetic ops.

  --mode stock   NeuSim as shipped. enable_dvfs defaults to False, so this takes the
                 branch that double-counts.
  --mode dvfs    enable_dvfs=True, the branch where the multiply is correct because
                 get_power_from_dvfs returns per-unit power.

measure_neusim_patched.py runs the same sweep with the patch applied to the tree.
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NEUSIM = os.environ.get(
    "NEUSIM_HOME", os.path.abspath(os.path.join(HERE, "..", "..", "NeuSim")))
sys.path.insert(0, NEUSIM)
sys.path.insert(0, HERE)

from synthetic_ops import OP_SPECS, CHIPS, PG_CONFIGS, STATIC_FIELDS, DYNAMIC_FIELDS  # noqa: E402

import neusim.npusim.frontend.Operator as Operator  # noqa: E402
import neusim.npusim.frontend.power_analysis_lib as pal  # noqa: E402
from neusim.configs.chips.ChipConfig import ChipConfig  # noqa: E402

CHIP_DIR = os.path.join(NEUSIM, "configs", "chips")



def build_op(spec):
    op = Operator.Operator()
    if spec["stats_cls"] == "einsum":
        op.stats = Operator.EinsumStatistics()
    else:
        op.stats = Operator.OperatorStatistics()
    op.op_type = Operator.OpType[spec["op_type"]]
    op.name = spec["name"]
    for k, v in spec["stats"].items():
        setattr(op.stats, k, v)
    return op


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["stock", "dvfs"], default="stock")
    args = ap.parse_args()


    out = {}
    for chip in CHIPS:
        cfg_raw = json.load(open(os.path.join(CHIP_DIR, chip + ".json")))
        cfg_raw = dict(cfg_raw)
        cfg_raw["enable_dvfs"] = args.mode == "dvfs"
        out[chip] = {}
        for pg in PG_CONFIGS:
            out[chip][pg] = {}
            for spec in OP_SPECS:
                config = ChipConfig(**cfg_raw)
                op = build_op(spec)
                # The artifact's call sequence exactly: no DVFS orchestration, no
                # regulator-efficiency stage. op.dvfs_* keep their defaults, so every
                # flops-util helper falls back to the chip config frequency.
                pgc = pal.get_power_gating_config(pg)
                pal.analyze_sa_static_energy(op, config, pgc)
                pal.analyze_vu_static_energy(op, config, pgc)
                pal.analyze_vmem_static_energy(op, config, pgc)
                pal.analyze_ici_static_energy(op, config, pgc)
                pal.analyze_hbm_static_energy(op, config, pgc)
                pal.analyze_other_static_energy(op, config, pgc)
                for t in (op.stats.sa_time_ns, op.stats.vu_time_ns,
                          op.stats.vmem_time_ns, op.stats.ici_time_ns):
                    if op.stats.execution_time_ns < t:
                        op.stats.execution_time_ns = t
                pal.analyze_dynamic_energy(op, config)
                rec = {f"static_{c}_J": getattr(op.stats, f) for c, f in STATIC_FIELDS.items()}
                rec.update({f"dynamic_{c}_J": getattr(op.stats, f) for c, f in DYNAMIC_FIELDS.items()})
                rec["execution_time_ns"] = op.stats.execution_time_ns
                rec["sa_time_ns"] = op.stats.sa_time_ns
                rec["vu_time_ns"] = op.stats.vu_time_ns
                out[chip][pg][spec["name"]] = rec
        cfg = ChipConfig(**cfg_raw)
        out[chip]["_config"] = {
            "num_sa": cfg.num_sa,
            "num_vu": cfg.num_vu,
            "freq_GHz": cfg.freq_GHz,
            "static_power_W_per_sa": cfg.static_power_W_per_sa,
            "static_power_W_per_vu": cfg.static_power_W_per_vu,
            "static_power_sa_W": cfg.static_power_sa_W,
            "static_power_vu_W": cfg.static_power_vu_W,
            "chip_static_power_W": cfg.static_power_W,
            "TDP_W": cfg.TDP_W,
        }
    json.dump(out, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
