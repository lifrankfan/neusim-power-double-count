"""Run one decode config through a simulator and report per-component energy.

This is how NeuSim expects you to drive it: build a config, hand it to an ops generator,
read the energy off the operators it returns. See NeuSim's single_model_example.ipynb.

    --variant stock     current NeuSim, as shipped
    --variant patched   current NeuSim with patches/fix-double-multiply.patch applied
    --variant artifact  the frozen ReGate MICRO'25 artifact

    --compare           run all three and tabulate them against the paper

stock and patched are two versions of one module and Python caches a module after its first
import, so each variant needs its own process. --compare spawns the three.
"""

import argparse
import csv
import subprocess
import json
import os
import sys
from contextlib import contextmanager

HERE = os.path.dirname(os.path.abspath(__file__))
NEUSIM = os.environ.get(
    "NEUSIM_HOME", os.path.abspath(os.path.join(HERE, "..", "NeuSim")))
ARTIFACT = os.path.join(HERE, "artifact", "ReGate")
PATCH   = os.path.join(HERE, "patches", "fix-double-multiply.patch")

# ReGate Table 1 defaults for LLM inference. Change these to sweep.
WORKLOAD = {
    "model": "llama3-8b",
    "chip": "tpuv5p",          # = NPU-D
    "global_batch_size": 1,
    "input_seqlen": 4096,
    "output_seqlen": 512,
    "num_chips": 1,
    "data_parallelism_degree": 1,
    "tensor_parallelism_degree": 1,
    "pipeline_parallelism_degree": 1,
    "pg_config": "NoPG",
    "enable_dvfs": False,
}
COMPONENTS = ["sa", "vu", "sram", "ici", "hbm", "other"]


def build(variant, out_csv):
    if variant == "artifact":
        # The artifact is importable by PYTHONPATH only, and reads RESULTS_DIR at import time.
        sys.path.insert(0, os.path.abspath(ARTIFACT))
        os.environ.setdefault("RESULTS_DIR", os.path.join(HERE, "out"))
        cfgdir = os.path.join(ARTIFACT, "trace_util", "llm_ops_generator", "configs")
        from trace_util.llm_ops_generator.llm_ops_generator import LLMOpsGeneratorInference
    else:
        sys.path.insert(0, NEUSIM)
        cfgdir = os.path.join(NEUSIM, "configs")
        from neusim.npusim.frontend.llm_ops_generator import LLMOpsGeneratorInference

    # Three JSON files merged into one flat dict, then overridden. This is what
    # neusim/tests/regression/regression_runner.py:_load_configs does.
    cfg = {
        **json.load(open(f"{cfgdir}/models/{WORKLOAD['model']}.json")),
        **json.load(open(f"{cfgdir}/chips/{WORKLOAD['chip']}.json")),
        **json.load(open(f"{cfgdir}/systems/system_config.json")),
    }
    cfg.update({k: v for k, v in WORKLOAD.items() if k not in ("model", "chip")})

    # global_batch_size alone does nothing. The ops generator reads batch size as
    #   self.batch_size = ceil(microbatch_size_ici / data_parallelism)
    # (llm_ops_generator.py:153), so a config that sets only global_batch_size runs at
    # batch 1. The shipped entry points derive the microbatch fields; a hand-built config
    # must too. This repeats run_sim.py:332-337 verbatim.
    from math import ceil
    gb = cfg["global_batch_size"]
    cfg["microbatch_size_ici"] = ceil(gb / cfg.get("data_parallel_degree_dcn", 1)
                                      / cfg["pipeline_parallelism_degree"]
                                      / cfg.get("pipeline_parallel_degree_dcn", 1))
    cfg["microbatch_size_dcn"] = ceil(gb / cfg.get("pipeline_parallel_degree_dcn", 1))

    cfg["output_file_path"] = out_csv
    return cfg, LLMOpsGeneratorInference


POWER_MODEL_REL = "neusim/npusim/backend/power_model.py"


@contextmanager
def patched_tree():
    """Apply patches/fix-double-multiply.patch to NeuSim for this run, then revert.

    The revert sits in a finally, so an exception inside still restores the file,
    and it refuses to start when the file already has local changes, so a crashed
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


def write_csv(path, ops):
    """Write the operators to CSV after the energy pass, as the last code cell of
    neusim/run_scripts/single_model_example.ipynb does.

    generate(dump_to_file=True) would write the file before the energy pass this
    script runs, giving every energy column zero.
    """
    rows = [op.to_csv_dict() for op in ops]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


PAPER = {"sa": "8-14", "vu": "1.9-5.6", "sram": "15.4-24.4",
         "hbm": "9.0-22.4", "ici": "5.3-12.0", "other": "39.1-45.8"}
"""ReGate section 3, per-component share of static energy, ranges over NPU-A..D."""


def _subrun(variant):
    """Run one variant in a fresh process and read its ###JSON### line back.

    A subprocess per variant, because stock and patched are two versions of the
    same module and Python caches a module after its first import. The two trees
    themselves do not collide; their module paths differ.
    """
    p = subprocess.run([sys.executable, os.path.abspath(__file__),
                        "--variant", variant, "--json"], capture_output=True, text=True)
    for line in p.stdout.splitlines():
        if line.startswith("###JSON###"):
            return json.loads(line[len("###JSON###"):])
    sys.exit(f"{variant} failed:\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}")


def compare_all():
    r = {v: _subrun(v) for v in ("artifact", "stock", "patched")}

    print("\nllama3-8b decode, tpuv5p (NPU-D), batch 1, NoPG. Share of static energy (%)\n")
    print(f"{'component':<10}{'ReGate §3':>12}{'artifact':>11}{'NeuSim stock':>14}"
          f"{'NeuSim patched':>16}")
    for c in COMPONENTS:
        row = [f"{c:<10}", f"{PAPER[c]:>12}"]
        for v in ("artifact", "stock", "patched"):
            row.append(f"{100*r[v]['static'][c]/r[v]['static_total']:>{11 if v=='artifact' else (14 if v=='stock' else 16)}.1f}")
        print("".join(row))

    sa = {v: r[v]["static"]["sa"] for v in ("artifact", "stock", "patched")}
    with open(os.path.join(NEUSIM, "configs", "chips",
                           WORKLOAD["chip"] + ".json")) as f:
        num_sa = json.load(f)["num_sa"]
    print("\nSA static energy for this run:")
    for v in ("artifact", "stock", "patched"):
        print(f"  {v:<9}{sa[v]:>10.3f} J")
    print(f"""
  stock is {sa['stock'] / sa['artifact']:.2f}x the artifact's energy but we expect {num_sa}x the energy at
  num_sa={num_sa}. This is because the regulator stage and SRAM still differ.
  isolation/ holds those fixed and measures the multiply on its own.""")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["stock", "patched", "artifact"], default="stock")
    ap.add_argument("--json", action="store_true", help="emit machine-readable output")
    ap.add_argument("--compare", action="store_true",
                    help="run all three variants and tabulate them against the paper")
    args = ap.parse_args()

    if args.compare:
        return compare_all()

    out_dir = os.path.join(HERE, "out", args.variant)
    os.makedirs(out_dir, exist_ok=True)

    if args.variant == "patched":
        with patched_tree():
            return run(args, out_dir)
    return run(args, out_dir)


def run(args, out_dir):
    cfg, OpsGen = build(args.variant, os.path.join(out_dir, "run.csv"))

    # Both trees driven the same way, the shape of
    # neusim/run_scripts/single_model_example.ipynb: generate the operators, then
    # run the energy pass explicitly with the gating policy named at the call site.
    if args.variant == "artifact":
        import trace_util.llm_ops_generator.power_analysis_lib as power_lib
    else:
        import neusim.npusim.frontend.power_analysis_lib as power_lib

    gen = OpsGen(cfg)
    # The artifact's generate() has no analyze_energy parameter; it does timing
    # only. Passing False asks NeuSim for the same thing.
    kw = {} if args.variant == "artifact" else {"analyze_energy": False}
    ops, prefill_ops, decode_ops = gen.generate(dump_to_file=False, **kw)
    for op in ops:
        power_lib.analyze_operator_energy(op, gen.config, pg_config=WORKLOAD["pg_config"])

    write_csv(cfg["output_file_path"], ops)

    # Each operator is stored once with a .count multiplier, so every sum is count-weighted.
    tot = lambda f: sum(getattr(o.stats, f) * o.stats.count for o in decode_ops)
    res = {"variant": args.variant,
           "static": {c: tot(f"static_energy_{c}_J") for c in COMPONENTS},
           "dynamic": {c: tot(f"dynamic_energy_{c}_J") for c in COMPONENTS}}
    res["static_total"] = sum(res["static"].values())
    res["dynamic_total"] = sum(res["dynamic"].values())
    res["grand_total"] = res["static_total"] + res["dynamic_total"]

    if args.json:
        print("###JSON###" + json.dumps(res))
        return

    print(f"\n=== {args.variant} :: {WORKLOAD['model']} decode on {WORKLOAD['chip']}, "
          f"batch {WORKLOAD['global_batch_size']}, {WORKLOAD['pg_config']} ===")
    print(f"{'component':<10}{'static J':>14}{'dynamic J':>14}{'% of static':>13}")
    for c in COMPONENTS:
        print(f"{c:<10}{res['static'][c]:>14.6e}{res['dynamic'][c]:>14.6e}"
              f"{100*res['static'][c]/res['static_total']:>12.1f}%")
    print(f"{'TOTAL':<10}{res['static_total']:>14.6e}{res['dynamic_total']:>14.6e}")
    print(f"\nstatic share of decode energy: "
          f"{100*res['static_total']/res['grand_total']:.1f}%")
    print(f"SA share of static energy    : "
          f"{100*res['static']['sa']/res['static_total']:.1f}%   (ReGate reports 8-14%)")


if __name__ == "__main__":
    main()
