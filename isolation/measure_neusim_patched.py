"""Run NeuSim with the fix actually applied to the tree, on the shared synthetic ops.

Applies patches/fix-double-multiply.patch to NeuSim for the run, then reverts it in a
finally, so this measures the real patched source rather than a simulation of it.
measure_neusim.py --mode stock measures the same sweep unpatched; dividing the two gives
the factor.

Writes JSON to stdout: {chip: {gating_config: {op_name: {static_*_J, dynamic_*_J}}}}
"""

import json
import os
import subprocess
import sys
from contextlib import contextmanager

HERE = os.path.dirname(os.path.abspath(__file__))
NEUSIM = os.environ.get(
    "NEUSIM_HOME", os.path.abspath(os.path.join(HERE, "..", "..", "NeuSim")))
PATCH = os.path.join(HERE, "..", "patches", "fix-double-multiply.patch")
POWER_MODEL_REL = "neusim/npusim/backend/power_model.py"
CHIP_DIR = os.path.join(NEUSIM, "configs", "chips")

sys.path.insert(0, HERE)
from synthetic_ops import OP_SPECS, CHIPS, PG_CONFIGS, STATIC_FIELDS, DYNAMIC_FIELDS  # noqa: E402


@contextmanager
def patched_tree():
    """Apply the patch to NeuSim for the block, then revert it in a finally.

    Refuses to start when the file already has local changes, so a crashed
    earlier run cannot be mistaken for a clean tree and patched on top of.
    """
    def git(*a):
        return subprocess.run(["git", "-C", NEUSIM] + list(a),
                              capture_output=True, text=True)

    if git("diff", "--quiet", "--", POWER_MODEL_REL).returncode != 0:
        sys.exit(f"REFUSED: {POWER_MODEL_REL} already has local changes in NeuSim.\n"
                 f"  Restore it first:  git -C {NEUSIM} checkout -- {POWER_MODEL_REL}")

    r = git("apply", PATCH)
    if r.returncode != 0:
        sys.exit(f"git apply failed. The patch no longer applies to this NeuSim:\n{r.stderr}")
    try:
        yield
    finally:
        rev = git("apply", "-R", PATCH)
        if rev.returncode != 0:
            sys.exit("COULD NOT REVERT. NeuSim is left modified.\n"
                     f"  git -C {NEUSIM} checkout -- {POWER_MODEL_REL}\n{rev.stderr}")


def build_op(Operator, spec):
    op = Operator.Operator()
    op.stats = (Operator.EinsumStatistics() if spec["stats_cls"] == "einsum"
                else Operator.OperatorStatistics())
    op.op_type = Operator.OpType[spec["op_type"]]
    op.name = spec["name"]
    for k, v in spec["stats"].items():
        setattr(op.stats, k, v)
    return op


def measure():
    """Import NeuSim and sweep. Called inside patched_tree, so the import picks
    up the patched file."""
    sys.path.insert(0, NEUSIM)
    import neusim.npusim.frontend.Operator as Operator
    import neusim.npusim.frontend.power_analysis_lib as pal
    from neusim.configs.chips.ChipConfig import ChipConfig

    out = {}
    for chip in CHIPS:
        cfg_raw = dict(json.load(open(os.path.join(CHIP_DIR, chip + ".json"))))
        cfg_raw["enable_dvfs"] = False
        out[chip] = {}
        for pg in PG_CONFIGS:
            out[chip][pg] = {}
            for s in OP_SPECS:
                config = ChipConfig(**cfg_raw)
                op = build_op(Operator, s)
                # The artifact's own entry point is these six calls in this
                # order (power_analysis_lib.py:1150-1156), which is why the
                # NeuSim side calls them by name rather than going through
                # NeuSim's analyze_operator_energy: that one adds DVFS setup,
                # time rescaling and a regulator stage the artifact has no
                # counterpart for.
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
                rec.update({f"dynamic_{c}_J": getattr(op.stats, f)
                            for c, f in DYNAMIC_FIELDS.items()})
                rec["execution_time_ns"] = op.stats.execution_time_ns
                rec["sa_time_ns"] = op.stats.sa_time_ns
                rec["vu_time_ns"] = op.stats.vu_time_ns
                out[chip][pg][s["name"]] = rec
    return out


def main():
    with patched_tree():
        out = measure()
    json.dump(out, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
