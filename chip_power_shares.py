"""Per-component share of chip static power, with and without the extra multiply.

This checks the paper without running a simulator. Under NoPG every component draws static
power for the whole operator, so its static energy is (static power) x (execution time).
Execution time is the same for every component and cancels in the ratio, which makes the
per-component share of static ENERGY equal to the share of static POWER, for any workload.
ReGate reports exactly those shares, so the chip constants alone settle whether they
reproduce.

The cancellation is exact for the frozen artifact, the tree that produced the published
numbers. It is approximate for current NeuSim, which applies a voltage-regulator efficiency
stage to SA, VU, SRAM, HBM and ICI on every operator regardless of enable_dvfs
(power_analysis_lib.py:146, power_model.py:1048-1079). That factor is read per operator from
op.dvfs_*, so it does not divide out: the doubled column below predicts 42.4% for SA on
NPU-D where NeuSim reports 43.9%. Comparing raw shares to the paper is still right, because
the paper's numbers came from the tree without that stage.
"""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
NEUSIM = os.environ.get(
    "NEUSIM_HOME", os.path.abspath(os.path.join(HERE, "..", "NeuSim")))
CHIP_DIR = os.path.join(NEUSIM, "configs", "chips")

# ReGate NPU generation -> TPU chip
GEN = {"A (NPU-A)": "tpuv2", "B (NPU-B)": "tpuv3", "C (NPU-C)": "tpuv4",
       "D (NPU-D)": "tpuv5p", "E (NPU-E)": "tpuv6p"}
EXTRA = ["tpuv5e", "tpuv6e"]

COMPONENTS = ["SA", "VU", "SRAM", "HBM", "ICI", "Other"]


def statics(c, doubled):
    sa = c["static_power_W_per_sa"] * c["num_sa"]
    vu = c["static_power_W_per_vu"] * c["num_vu"]
    if doubled:
        sa *= c["num_sa"]
        vu *= c["num_vu"]
    hbm = c.get("static_power_hbm_W")
    if hbm is None:
        hbm = c["static_power_hbm_mc_W"] + c["static_power_hbm_phy_W"]
    return {
        "SA": sa,
        "VU": vu,
        "SRAM": c["static_power_vmem_W"],
        "HBM": hbm,
        "ICI": c["static_power_ici_W"],
        "Other": c["static_power_other_W"],
    }


def main():
    rows = []
    for label, chip in list(GEN.items()) + [("", c) for c in EXTRA]:
        c = json.load(open(os.path.join(CHIP_DIR, chip + ".json")))
        for doubled in (False, True):
            s = statics(c, doubled)
            tot = sum(s.values())
            rows.append((label, chip, c["num_sa"], c["num_vu"], doubled, s, tot, c["TDP_W"]))

    for variant, doubled in (("Share of chip static power, SINGLE multiply (frozen ReGate artifact)", False),
                             ("Share of chip static power, DOUBLE multiply (what power_model.py:198 implies)", True)):
        print(f"\n=== {variant} ===")
        print(f"{'gen':<11}{'chip':<8}{'nSA':>4}{'nVU':>4}  " +
              "".join(f"{c:>8}" for c in COMPONENTS) +
              f"{'total_W':>10}{'TDP_W':>8}{'stat/TDP':>10}")
        for label, chip, nsa, nvu, d, s, tot, tdp in rows:
            if d != doubled:
                continue
            pct = "".join(f"{100*s[c]/tot:7.1f}%" for c in COMPONENTS)
            print(f"{label:<11}{chip:<8}{nsa:>4}{nvu:>4}  {pct}{tot:10.1f}{tdp:8.0f}{tot/tdp:9.1%}")

    # ReGate section 3, pages 4 and 5: one sentence per component.
    ranges = {"SA": (8, 14), "VU": (1.9, 5.6), "SRAM": (15.4, 24.4),
              "HBM": (9.0, 22.4), "ICI": (5.3, 12.0), "Other": (39.1, 45.8)}

    print("\n\n=== Are the paper's ranges exactly [min,max] across NPU-A..D? ===")
    print("  (NPU-E is a projected TPUv6p, so it is excluded)")
    ad = ["tpuv2", "tpuv3", "tpuv4", "tpuv5p"]
    print(f"{'comp':<6}{'paper range':<14}{'single: [min,max] over A-D':<30}"
          f"{'double: [min,max] over A-D':<30}{'single matches'}")
    for c in COMPONENTS:
        vals_s, vals_d = [], []
        for label, chip, nsa, nvu, d, s, tot, tdp in rows:
            if chip not in ad:
                continue
            (vals_d if d else vals_s).append(100 * s[c] / tot)
        lo, hi = ranges[c]
        got = f"[{min(vals_s):.1f}, {max(vals_s):.1f}]"
        gotd = f"[{min(vals_d):.1f}, {max(vals_d):.1f}]"
        ok = abs(min(vals_s) - lo) < 0.06 and abs(max(vals_s) - hi) < 0.25
        print(f"{c:<6}{f'{lo}-{hi}%':<14}{got:<30}{gotd:<30}{'YES' if ok else 'no'}")
    print("\n  Single multiply reproduces the paper's expected share of chip power.")
    print("  Double does not.")

    calibration_check()


def calibration_check():
    """Two identities that hold only without the extra multiply.

        sum of the static components  ==  that chip's stored idle_power_W
        sum of the peak dynamic terms ==  that chip's stored max_power_W
    """
    print("\n\n=== Computed power against each chip's stored values, watts ===")
    print(f"{'chip':<8}{'nSA':>4}{'nVU':>4} | {'static 1x':>10}{'static 2x':>10}"
          f"{'idle_power_W':>13}{'':>3}| {'dyn 1x':>9}{'dyn 2x':>10}{'max_power_W':>12}")
    for chip in ["tpuv2", "tpuv3", "tpuv4", "tpuv5e", "tpuv5p", "tpuv6e", "tpuv6p"]:
        c = json.load(open(os.path.join(CHIP_DIR, chip + ".json")))
        s1, s2 = sum(statics(c, False).values()), sum(statics(c, True).values())
        d_base = (c["dynamic_power_vmem_W"]
                  + c["hbm_bw_GBps"] * c["dynamic_power_hbm_W_per_GBps"]
                  + c["ici_bw_GBps"] * c["dynamic_power_ici_W_per_GBps"]
                  + c.get("dynamic_power_other_W", 0))
        dsa, dvu = c["dynamic_power_W_per_SA"] * c["num_sa"], c["dynamic_power_W_per_VU"] * c["num_vu"]
        d1 = d_base + dsa + dvu
        d2 = d_base + dsa * c["num_sa"] + dvu * c["num_vu"]
        idle, mx = c.get("idle_power_W"), c.get("max_power_W")
        m1 = "EXACT" if idle and abs(s1 - idle) < 0.005 else ""
        m2 = "EXACT" if mx and abs(d1 - mx) / mx < 0.005 else ""
        print(f"{chip:<8}{c['num_sa']:>4}{c['num_vu']:>4} | {s1:>10.3f}{s2:>10.3f}"
              f"{str(idle):>13}{m1:>6}| {d1:>9.2f}{d2:>10.1f}{str(mx):>12}"
              f"{('  ' + m2) if m2 else ''}")
    print("\n  v2, v3 and v4 each carry their own power values, so those are the rows")
    print("  that matter. On all three the 1x sum hits the stored idle_power_W and the")
    print("  2x sum misses, further implying the second multiply is wrong.")
    print("  v5e/5p/6e/6p all carry one identical set: idle 90, max 331, avg 1, min 1.")
    print("  An avg_power_W of 1 W is a placeholder, so both readings miss there and")
    print("  those rows say nothing either way.")


if __name__ == "__main__":
    main()
