# Part 3 – Extension: How identical are the "identical" sections of the line?

**Research question:** can a single level of component disorder, measured directly
along our line, account simultaneously for the scatter in its dispersion relation and
the swings in its input impedance?

All scripts are run from this folder (press Run in VS Code). Each analysis script
builds its paths from its own location, and writes into a **new timestamped run
folder** (`run_<date>_<time>/`) so earlier results are never overwritten. Everything
a script prints is also saved as a `*_results.txt` file in that run folder.

---

## Folder structure

```
Part 3 - Extension/
├── README.md                     this file
│
├── ── scripts ────────────────────────────────────────────────────────────
├── v_testing.py                  circuit-model check (|V1| vs 3|V3| - 2 V_EMF)
├── reflection_testing.py         Z_in swings vs Monte Carlo disorder (run after ext2)
├── ext_sections_analysis.py      session 2: block-by-block map of the line (node map)
├── ext2_loss_analysis.py         session 3: measuring the loss R(f) (energy balance)
├── ext3_disorder_analysis.py     final: all disorder estimates + termination test
│
├── ── input data copied from Part 2 ─────────────────────────────────────
├── task26_file_fits.csv          Task 2.6 per-file sine fits (from Part 2 run 2026-11-28_23-37-36)
├── task26_phase_points.csv       Task 2.6 phase points, incl. Z_in (same run)
│
├── ── raw oscilloscope data (CSV: time, C1, C2, C3) ──────────────────────
├── sections_data/                     session 2 node map         F<freq>-<node>.CSV
├── low-frequency_node_map_data/       session 3 low-f node map   L<freq>-<node>.CSV
├── matched_termination_control_data/  session 3 matched control  M-N<n>.CSV
├── Termination=75_data/               session 3 R_T = 70.6 ohm   T75-N<n>.CSV
├── Termination=300_data/              session 3 R_T = 299.8 ohm  T300-N<n>.CSV
├── repeats_re-clip/                   session 3 re-clip repeats  R<repeat>-N<n>.CSV
│
├── ── outputs ────────────────────────────────────────────────────────────
├── reflections.png               old output of reflection_testing.py (before update)
├── ext_output/run_*/             outputs of ext_sections_analysis.py
├── ext2_output/run_*/            outputs of ext2_loss_analysis.py
├── reflection_output/run_*/      outputs of reflection_testing.py
└── ext3_output/run_*/            outputs of ext3_disorder_analysis.py
```

**Channels in every CSV:** C1 = node 0 (V_in), C2 = probe 2 (node given in the file
name, or node 40), C3 = input BNC (generator side of the 100 ohm resistor).
**`<n>`** is the Task 2.6 phase-point number; the frequencies are listed in the
table at the bottom.

---

## Scripts

### `v_testing.py` – circuit-model consistency check
- **Reads:** `task26_file_fits.csv`
- **Does:** plots V_out/V_EMF against frequency, and |V1| against |V3| with the line
  |V1| = 3|V3| - 2 V_EMF (same current through the 50 ohm and 100 ohm resistors).
- **Note:** a consistency check only – V_EMF was computed from the same two channels.
  The real evidence for the circuit model is that V_EMF is constant (1.98–1.99 V).

### `reflection_testing.py` – how much disorder do the Z_in swings imply? (run after `ext2`)
- **Reads:** `task26_phase_points.csv` (dataset A), `matched_termination_control_data/`
  (dataset B), and `Termination=75_data/`, `Termination=300_data/` (to fix Z0).
- **Does:**
  1. Reference = uniform line with the **measured** loss
     (R = 0.499 + 0.928 √(f/100 kHz) + 1.82 (f/100 kHz)² ohm per inductor, from `ext2`).
  2. Z0 fitted once from the low-frequency points (< 60 kHz) of all three session-3
     terminations (R_T and Z0 are degenerate with only one termination).
  3. R_T: measured (142.8 ohm) for dataset B; **fitted** for dataset A (Task 2.6, value
     not recorded) from its low-frequency points. Valid because the high-frequency swings
     do not depend on R_T (termination test), so the fit cannot absorb them.
  4. Swing measure S = rms of ln(|Z_meas| / |Z_uniform|) over the phase points, with a
     bootstrap error bar plus the R_T and Z0 uncertainties.
  5. Monte Carlo: random-component lines (L within ±20t %, C within ±10t %) with the same
     loss and R_T, evaluated at their own phase points → S against disorder level t;
     the t where the simulations match the measured S.
- **Writes:** `reflection_output/run_*/` – `reflection_results.txt`, `reflections.png`
- **Settings:** loss coefficients `LOSS_A`, `LOSS_B` (update if `ext2` changes),
  `F_FIT_MAX`, `T_LEVELS`, `N_MC`.

### `ext_sections_analysis.py` – block-by-block map of the line (session 2)
- **Reads:** `sections_data/`, `task26_phase_points.csv`
- **Does:**
  1. Sine fit (C1, C2, C3) of every file; frequency measured from the data.
  2. Channel calibration from the node-0 files (gain, timing skew; outliers replaced).
  3. Uncertainty model from the repeat sweep at 115 kHz (drift ~0.14 % of the phase).
  4. Fits a uniform line and a 10-block line (own L, C per 4 sections) to V_m/V_0 at
     all nodes and frequencies; F-test between them.
  5. Simulation check: refits synthetic lines with known blocks (bias, scatter).
  6. Predicts the Task 2.6 Z_in with each model (independent test).
- **Writes:** `ext_output/run_*/` – `ext_results.txt`, `ext_block_values.csv/.png`,
  `ext_node_map.png`, `ext_zin_prediction.png`, `ext_file_fits.csv`
- **Settings:** `EXCLUDE` (bad files), `FIT_MAX_KHZ` (set to 35 for the low-frequency
  robustness check – only 5.9 and 30 kHz are properly sampled by the 4-node hoops).

### `ext2_loss_analysis.py` – measuring the loss R(f) (session 3)
- **Reads:** `matched_termination_control_data/`, `Termination=75_data/`, `Termination=300_data/`
- **Does:**
  1. Sine fit of every file; power in P_in = ½ Re(V0 I0*), power out P_out = ½|V40|²/R_T,
     efficiency η = P_out/P_in. Lossless L and C cannot dissipate power, so η measures
     the loss largely independently of the component disorder.
  2. Fits η (60 points) with a uniform lossy line for every candidate mechanism:
     copper (DC), skin effect (√f), core hysteresis (f), eddy current / proximity (f²),
     capacitor dielectric loss (tan δ), combinations, Steinmetz power law (f^p).
     Repeated for Z0 = 125, 135, 145 ohm.
  3. "Measured" R at each frequency: inverts η for a single loss resistance at each
     frequency and termination (no assumed frequency dependence); mean ± s.e. over the
     three terminations, plus the multimeter DC point. Every mechanism is also fitted
     directly to these points.
  4. Models are compared by their rms residual (k = number of fitted parameters).
- **Writes:** `ext2_output/run_*/` – `ext2_results.txt`, `ext2_efficiency.csv`,
  `ext2_measured_R.csv`, `ext2_loss_models.png` (all fits against the measured η),
  `ext2_loss_resistance.png` (measured R(f) points with all fitted mechanisms)
- **Measured constants used:** R_DC = (20.0 − 0.03)/40 = 0.499 ohm per inductor,
  R_IN = 99.6 ohm, R_T = 142.8 / 70.6 / 299.8 ohm (minus 0.03 ohm lead resistance).
- **Result:** the loss needs a term growing like f² (eddy currents or proximity effect)
  plus a smaller low-frequency term (best: skin + eddy). Skin effect, hysteresis or
  dielectric loss alone are ruled out.

**Run order:** `ext2_loss_analysis.py` → `reflection_testing.py` → `ext3_disorder_analysis.py`
(`ext_sections_analysis.py` and `v_testing.py` are independent).

### `ext3_disorder_analysis.py` – final analysis: one disorder level for everything?
- **Reads:** `sections_data/`, `low-frequency_node_map_data/`, `task26_phase_points.csv`,
  `matched_termination_control_data/`, `Termination=75_data/`, `Termination=300_data/`
- **Uses from earlier scripts (settings at the top – update if those change):**
  loss `LOSS_A`, `LOSS_B` (ext2), `Z0` = 126.1 ohm and `RT_26` = 176.4 ohm
  (reflection_testing), and the Z_in disorder estimates `ZIN_T` (reflection_testing).
- **Does:**
  1. **Node map:** 10-block model fitted to the properly sampled sweeps (< 45 kHz: 5.9, 10,
     20, 30, 30, 40 kHz) with the measured loss fixed; channel calibration from all
     node-0 files. The block-to-block spread of sqrt(LC) is converted into a disorder
     level t by fitting synthetic node maps from random-component lines the same way
     (this replaces the old "× 2 per component" assumption).
  2. **Dispersion scatter:** rms scatter of the Task 2.6 phase points about f_c sin(nπ/80)
     compared with random-component lines (same loss, R_T, Z0, visual-bound noise).
  3. **Termination test:** leftover swings ln|Z_meas / Z_uniform lossy| for the three
     terminations – correlation and rms difference, low n and near cut-off.
  4. **Comparison** of all disorder estimates: weighted mean and χ² consistency test.
- **Writes:** `ext3_output/run_*/` – `ext3_results.txt`, `ext3_disorder_estimates.png`,
  `ext3_termination_test.png`
- **Run time:** ~20 min (the synthetic node-map fits). For a quick test run set the
  environment variable `N_SYN_BLOCK=2` (node-map estimate then unreliable).
- **Disorder level t:** components spread uniformly within t × the rated tolerance
  (L ±20t %, C ±10t %); spread of sqrt(LC) per component = 6.45 t %.

---

## Known data issues (handled or to be handled in the scripts)

| Data | Issue | Handling |
|---|---|---|
| `sections_data/F130-*` | Actually at **115.000 kHz** (generator not changed) | Used as a repeat sweep at 115 kHz |
| `sections_data/F5-*`, `F62-*` | Really 5.852 kHz and 62.930 kHz | Frequencies measured from the data |
| `sections_data/F30-01` | Cut-off duplicate of `F30-24`, no C3 | Excluded |
| `sections_data/F30-0` | Calibration phase +16 mrad (expected ~0.4) | Replaced by the timing-skew model |
| `low-frequency_node_map_data/L30-12` | Probe 2 not connected (3.6 mV) | Exclude |
| `low-frequency_node_map_data/L10-16` | Circuit disturbed (Z_in 104 ohm at 79°) | Exclude |
| `low-frequency_node_map_data/L20-*` | Z_in steps 137.0 → 143.3 ohm between nodes 16 and 20 | Separate R_T fitted for nodes 20–40 (ext3) |
| `repeats_re-clip/` | Termination unknown (not the matched setting; not consistent with an open end either) | Used only for measurement noise |
| above 40 kHz node maps | Standing-wave ripple shorter than the 4-node hoop spacing | Undersampled; low-f fit as check |

## Measured constants (session 3, multimeter)

| Quantity | Value |
|---|---|
| Lead resistance | 0.03 ohm |
| Line DC resistance, node 0 → node 40 | 20.0 ohm |
| Input resistor | 99.6 ohm |
| R_T matched / "75" / "300" | 142.8 / 70.6 / 299.8 ohm |
| Generator EMF (from C1, C3) | 1.98–1.99 V (Load = High-Z, 4 Vpp) |

## Phase-point frequencies used in session 3 (`N<n>` in file names)

| n | f (kHz) | n | f (kHz) | n | f (kHz) | n | f (kHz) |
|---|---|---|---|---|---|---|---|
| 1 | 5.875 | 16 | 88.805 | 20 | 106.550 | 25 | 125.150 |
| 5 | 29.485 | 17 | 93.120 | 21 | 110.800 | 26 | 127.800 |
| 10 | 57.745 | 18 | 97.815 | 22 | 114.450 | 27 | 131.550 |
| 15 | 83.460 | 19 | 101.850 | 23 | 118.150 | 28 | 134.700 |
| | | | | 24 | 121.550 | 29 | 136.800 |
| | | | | | | 30 | 139.046 |
| | | | | | | 31 | 141.300 |
