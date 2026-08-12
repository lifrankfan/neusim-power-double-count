# NeuSim double-counts SA and VU power

NeuSim multiplies systolic-array and vector-unit power by the unit count twice on the default
branch. SA static and dynamic energy both come out `num_sa` times too large (eight times on
NPU-D), and VU the same way by `num_vu`. Every other component is correct.

```python
# NeuSim/neusim/npusim/backend/power_model.py:194-198   (analyze_sa_static_energy)
if config.enable_dvfs:
    _, static_sa_W = get_power_from_dvfs("SA", op.dvfs_sa)   # per-SA, needs the multiply
else:
    static_sa_W = config.static_power_sa_W                   # already per_sa * num_sa
static_sa_W *= config.num_sa                                 # applied to BOTH branches
```

```python
# NeuSim/neusim/configs/chips/ChipConfig.py:119-120
def static_power_sa_W(self) -> float:
    return self.static_power_W_per_sa * self.num_sa
```

The multiply belongs to the DVFS branch, whose lookup table returns per-SA power
(`NeuSim/neusim/npusim/backend/dvfs_power_getter.py:43`, "SA and VU points are for a single
SA/VU"). It sits outside the if/else, so it also hits the branch whose input is already a chip
total. `enable_dvfs` defaults to `False` (`ChipConfig.py:93`), no shipped chip config sets it,
and `NeuSim/neusim/run_scripts/energy_operator_analysis_main.py:85-86` sets it only under a
non-default `--dvfs_policy`. The `else` branch is the one that runs.

Moving the multiply inside the branch that needs it:

```python
# NeuSim/neusim/npusim/backend/power_model.py:199-205   (after the patch)
if config.enable_dvfs:
    _, static_sa_W = get_power_from_dvfs("SA", op.dvfs_sa)
    static_sa_W *= config.num_sa                             # per-SA, so scale it
else:
    static_sa_W = config.static_power_sa_W                   # already a chip total
```

Four sites carry it: SA static (`power_model.py:198`), VU static (`:370`), and SA/VU dynamic
(`:178-179`, where the unit count is folded into the energy expression instead of sitting on
its own line). `patches/fix-double-multiply.patch` covers all four and applies cleanly to
NeuSim `58fbd3f`:

```bash
git -C $NEUSIM_HOME apply patches/fix-double-multiply.patch
```

The `enable_dvfs=True` path was already correct and stays correct: across the same 1680 cells
with the flag on, 1660 are bit-identical patched against unpatched. The other 20 are all
`dynamic_vu_J` on tpuv5e and tpuv5p, whose `num_vu` is not a power of two, and differ by at
most 1.7e-16 from multiplication order.

## Results

llama3-8b decode on NPU-D at batch 1, ReGate's default config, through three trees: the frozen
ReGate artifact, current NeuSim unmodified (`stock`), and NeuSim with the patch (`patched`).
Share of static energy:

| component    | ReGate §3  | frozen artifact | NeuSim, stock  | NeuSim, patched |
| ------------ | ----------- | --------------- | -------------- | --------------- |
| **SA** | 8–14%      | 9.5             | **43.9** | **10.1**  |
| **VU** | 1.9–5.6%   | 2.5             | **8.6**  | **2.6**   |
| SRAM         | 15.4–24.4% | 21.1            | 12.0           | 22.1            |
| HBM          | 9.0–22.4%  | 22.4            | 12.2           | 22.5            |
| ICI          | 5.3–12.0%  | 5.3             | 3.9            | 7.2             |
| Other        | 39.1–45.8% | 39.1            | 19.2           | 35.4            |

*`run_workload.py:152`*

The artifact is inside all six ranges; stock misses five. The patch restores SA and VU, the
two the multiply touches. HBM and `other` stay outside for the three reasons under Notes.

## Evidence

Under `NoPG` every component draws static power for the whole operator, so execution time
cancels and each component's share of static *energy* equals its share of static *power*. The
published shares are therefore checkable from the chip JSONs alone, with no simulator:

| component | ReGate §3   | single multiply, A–D  | double multiply |
| --------- | ------------ | ---------------------- | --------------- |
| SA        | 8%–14%      | **8.0 – 14.2**  | 12.8 – 47.8    |
| VU        | 1.9%–5.6%   | **1.9 – 5.6**   | 4.2 – 17.9     |
| SRAM      | 15.4%–24.4% | **15.4 – 24.4** | 10.0 – 19.6    |
| HBM       | 9.0%–22.4%  | **9.0 – 22.4**  | 6.1 – 12.5     |
| ICI       | 5.3%–12.0%  | **5.3 – 12.0**  | 3.0 – 9.6      |
| Other     | 39.1%–45.8% | **39.1 – 45.8** | 18.5 – 35.3    |

*`chip_power_shares.py:63`*

All six reproduce, both endpoints. Two calibration identities agree: without the extra factor
the static components sum to each chip's stored `idle_power_W` (53.000, 84.000, 90.000 W on
v2, v3, v4), and the peak dynamic terms sum to `max_power_W` on v4 (192.25 against 192) and
v5p (330.07 against 331). With the extra factor, none of the five match.
*(`chip_power_shares.py:130`)*

Feeding identical operator statistics to both power models isolates the factor. Four
hand-written operators (`isolation/synthetic_ops.py`) across 7 chips × 5 gating configs ×
4 operators × 12 energy fields = **1680 cells**:

```
chip     num_sa   artifact (J)    NeuSim (J)   ratio
tpuv2         2    0.000424000   0.000848000   2.000
tpuv3         4    0.001194667   0.004778667   4.000
tpuv4         8    0.000977600   0.007820800   8.000
tpuv5p        8    0.001086952   0.008695616   8.000
tpuv6p        8    0.001422354   0.011378834   8.000
```

*`isolation/compare_power_models.py:53`*

The ratio follows `num_sa` exactly, chip by chip. A leakage guardband or a units slip would
give one constant instead.

## Verify

```bash
git submodule update --init   # artifact/ReGate, the frozen MICRO'25 tree
conda activate neusim         # needs pydantic, absl-py, numpy, Cython
./run_all.sh                  # regenerates every table above
```

Full output is committed as [`RESULTS.txt`](RESULTS.txt). Export NeuSim with `$NEUSIM_HOME`,
 override with `PY=... NEUSIM_HOME=... ./run_all.sh`.

## Layout

```
run_all.sh             regenerate everything, write RESULTS.txt
RESULTS.txt            the output of one run
chip_power_shares.py   the paper's ranges from the chip constants, no simulator
run_workload.py        one config through one codebase; --compare does all three
isolation/             identical inputs into each power model, to measure the factor
patches/               fix-double-multiply.patch
artifact/ReGate/       submodule: github.com/platformxlab/ReGate @ 004dbfc
```

Verified against NeuSim `58fbd3f`.

## Notes

NeuSim also adds a voltage-regulator stage
(`NeuSim/neusim/npusim/frontend/power_analysis_lib.py:146` calling
`NeuSim/neusim/npusim/backend/power_model.py:1048-1079`), changed the SRAM timing model, and
clocks tpuv5p at 1.70 GHz where the artifact uses 1.75. An end-to-end ratio carries all four
changes at once, which is why the isolated power-model comparison is the controlled
measurement. The 9.41 an end-to-end run shows is not the size of the defect.
# neusim-power-double-count
