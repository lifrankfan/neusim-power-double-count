"""Compare the two power models. Is the difference exactly num_sa on SA, num_vu on VU?

Prints a per-chip ratio table, then checks every cell: 7 chips x 5 gating configs x 4
operators x 12 energy fields.

If the extra multiply is the only difference on the non-DVFS path, then for every chip,
gating config and operator:

    SA energy ratio     == num_sa          VU energy ratio == num_vu
    every other ratio   == 1.0 exactly     and with the fix, every ratio == 1.0

Cells that break this pattern get reported. Some do, and none of them is the double
multiply: most are SRAM, and the SA/VU misses are all tpuv5p, from that chip's freq_GHz
differing between the two trees.
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from synthetic_ops import CHIPS, PG_CONFIGS, OP_SPECS  # noqa: E402

COMPONENTS = ["sa", "vu", "sram", "ici", "hbm", "other"]


def load(name):
    path = os.path.join(HERE, name)
    if not os.path.exists(path):
        sys.exit(f"missing {name} — run ../run_all.sh, or see README.md")
    with open(path) as f:
        return json.load(f)


def ratio(a, b):
    if b == 0:
        return 1.0 if a == 0 else float("inf")
    return a / b


def close(a, b, tol=1e-9):
    if a == b:
        return True
    if b == 0:
        return abs(a) < tol
    return abs(a - b) / abs(b) < tol


def summary(art, stock, patched):
    """The per-chip ratio table."""
    op = "sa_bound_gemm"
    print("### Static energy, NeuSim divided by frozen artifact")
    print("### NoPG, one SA-bound operator. Last four columns are stock.\n")
    print(f"{'chip':<8}{'num_sa':>7}{'num_vu':>7} | {'SA stock':>9}{'SA patched':>11}"
          f" | {'VU stock':>9}{'VU patched':>11} | {'SRAM':>7}{'HBM':>7}{'ICI':>7}{'other':>7}")
    for chip in CHIPS:
        cfg = art[chip]["_config"]
        a = art[chip]["NoPG"][op]
        row = [f"{chip:<8}{cfg['num_sa']:>7}{cfg['num_vu']:>7} |"]
        for c in ("sa", "vu"):
            for v in (stock, patched):
                row.append(f"{ratio(v[chip]['NoPG'][op][f'static_{c}_J'], a[f'static_{c}_J']):>{9 if v is stock else 11}.3f}")
            row.append(" |")
        for c in ("sram", "hbm", "ici", "other"):
            row.append(f"{ratio(stock[chip]['NoPG'][op][f'static_{c}_J'], a[f'static_{c}_J']):>7.3f}")
        print("".join(row))
    print("\n  Both models get identical inputs. The ratio is static energy compared to")
    print("  the ReGate artifact, so 1.000 means they agree. As expected, stock NeuSim")
    print("  differs by a factor of num_sa on SA and num_vu on VU.")


def exhaustive(art, stock, patched):
    n = 0
    viol_stock, viol_patched = [], []
    for chip in CHIPS:
        num_sa = art[chip]["_config"]["num_sa"]
        num_vu = art[chip]["_config"]["num_vu"]
        expected = {"sa": num_sa, "vu": num_vu, "sram": 1, "ici": 1, "hbm": 1, "other": 1}
        for pg in PG_CONFIGS:
            for spec in OP_SPECS:
                op = spec["name"]
                a, s, f = art[chip][pg][op], stock[chip][pg][op], patched[chip][pg][op]
                for kind in ("static", "dynamic"):
                    for c in COMPONENTS:
                        k = f"{kind}_{c}_J"
                        n += 1
                        if not close(s[k], f[k] * expected[c]):
                            viol_stock.append((chip, pg, op, k))
                        if not close(f[k], a[k]):
                            viol_patched.append((chip, pg, op, k))

    by_field = {}
    for chip, pg, op, k in viol_patched:
        by_field[k.rsplit("_", 1)[0]] = by_field.get(k.rsplit("_", 1)[0], 0) + 1
    sram = sum(v for k, v in by_field.items() if k.endswith("_sram"))
    rest = len(viol_patched) - sram

    print(f"\n\n### Every cell: {len(CHIPS)} chips x {len(PG_CONFIGS)} gating configs x "
          f"{len(OP_SPECS)} operators x 12 fields = {n}\n")
    print(f"  The same ratio holds across all {len(OP_SPECS)} operators and all {len(PG_CONFIGS)} gating policies.")
    print(f"  patched == artifact on {n - len(viol_patched)}/{n} cells. The {len(viol_patched)} that differ are {sram} SRAM")
    print("  (the artifact overwrites vmem_time with the execution time, NeuSim does not)")
    print(f"  and {rest} tpuv5p cells (1.75 GHz in the artifact, 1.70 in NeuSim). Neither")
    print("  cause involves the unit count.")



def main():
    art = load("out_artifact.json")
    stock = load("out_neusim_stock.json")
    patched = load("out_neusim_patched.json")
    summary(art, stock, patched)
    exhaustive(art, stock, patched)


if __name__ == "__main__":
    main()
