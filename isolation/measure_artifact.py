"""Measure the frozen ReGate MICRO'25 artifact's power model on the shared synthetic ops.

Writes JSON to stdout: {chip: {gating_config: {op_name: {static_*_J, dynamic_*_J, times}}}}
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ARTIFACT = os.path.join(HERE, "..", "artifact", "ReGate")
sys.path.insert(0, os.path.abspath(ARTIFACT))

sys.path.insert(0, HERE)
from synthetic_ops import OP_SPECS, CHIPS, PG_CONFIGS, STATIC_FIELDS, DYNAMIC_FIELDS  # noqa: E402

import trace_util.llm_ops_generator.Operator as Operator  # noqa: E402
import trace_util.llm_ops_generator.power_analysis_lib as pal  # noqa: E402
from trace_util.llm_ops_generator.configs.chips.ChipConfig import ChipConfig  # noqa: E402

CHIP_DIR = os.path.join(ARTIFACT, "trace_util", "llm_ops_generator", "configs", "chips")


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
    out = {}
    for chip in CHIPS:
        cfg_raw = json.load(open(os.path.join(CHIP_DIR, chip + ".json")))
        out[chip] = {}
        for pg in PG_CONFIGS:
            out[chip][pg] = {}
            for spec in OP_SPECS:
                config = ChipConfig(**cfg_raw)
                op = build_op(spec)
                pal.analyze_operator_energy(op, config, pg)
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
