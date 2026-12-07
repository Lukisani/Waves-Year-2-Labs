# `ext3_disorder_analysis.py` — independent disorder estimates and the final answer

**Run order:** **third** and last of the final scripts (`ext2_loss_analysis.py` → `reflection_testing.py` → `ext3_disorder_analysis.py`). It uses the loss from `ext2` and $Z_0$, the Task 2.6 $R_T$ and the two $Z_\text{in}$ disorder estimates from `reflection_testing.py`. Takes about 20 minutes (mostly the synthetic node maps).

## What it does, in one paragraph

It produces two more estimates of the disorder level $t$ from completely different observables — the **node-by-node map** of the line and the **scatter of the phase-point frequencies** — each converted into $t$ by simulating random lines and analysing them exactly like the data. It runs the **termination test**, which shows the $Z_\text{in}$ swings are generated inside the line. Finally it combines all four estimates (two from `reflection_testing.py`, two from here) into a weighted mean and tests whether they agree, which answers the research question.

## The disorder parameter

Components are drawn uniformly within $\pm 20t$ % ($L$) and $\pm 10t$ % ($C$); $t = 1$ is the full rated tolerance. The spread of $\sqrt{LC}$ per component is

$$\sigma_{\sqrt{LC}} = \tfrac12\sqrt{\left(\tfrac{0.20t}{\sqrt3}\right)^2 + \left(\tfrac{0.10t}{\sqrt3}\right)^2} = 6.45\,t\ \%$$

stored as `SIG_PER_T` (the value at $t = 1$).

## Inputs

| Input | Used for |
|---|---|
| `sections_data/` (`F<kHz>-<node>.CSV`, session 2) | Node map (only sweeps below 45 kHz) and channel calibration |
| `low-frequency_node_map_data/` (`L<kHz>-<node>.CSV`, session 3) | Node map and calibration |
| `task26_phase_points.csv` | Dispersion scatter |
| `matched_termination_control_data/`, `Termination=75_data/`, `Termination=300_data/` | Termination test |

Node-map CSVs: C1 at node 0, C2 at the node in the file name, C3 at the input BNC.

## Outputs

`ext3_output/run_<date>_<time>/` with `ext3_results.txt` (console log), `ext3_disorder_estimates.png` and `ext3_termination_test.png`.

---

## Section by section

### Docstring (lines 1–28)

The five parts of the analysis and the inputs/outputs.

### Settings (lines 42–77)

| Name | Value | Meaning |
|---|---|---|
| `NODE_DIRS` | folder → `s2`/`s3` | Node-map folders and which session they belong to (calibration is per session) |
| `EXCLUDE` | `F30-01`, `L30-12`, `L10-16` | Bad files: a duplicate with no C3; a disconnected probe; a disturbed circuit |
| `NODEMAP_FMAX` | 45 kHz | Only sweeps below this are fitted: above ~40 kHz the 4-node hoop spacing undersamples the standing waves |
| `SPLIT_RT` | `("s3", 20): 20` | In the session-3 20 kHz sweep $Z_\text{in}$ stepped (137 → 143 Ω) between nodes 16 and 20, so nodes ≥ 20 get their own fitted $R_T$ |
| `TERM_DIRS` | 3 folders | Termination test data and measured $R_T$ |
| `N`, `BLOCK`, `NB` | 40, 4, 10 | Sections, sections per block (= hoop spacing), number of blocks |
| `SQ` | 2.1141 µs | $\sqrt{LC}$ from the dispersion fit |
| `Z0` | 126.1 Ω | From `reflection_testing.py` |
| `RT_S3` | 142.77 Ω | Session-3 matched termination (measured, lead subtracted) |
| `RT_26` | 176.4 Ω | Task 2.6 termination (fitted in `reflection_testing.py`) |
| `LOSS_A`, `LOSS_B` | 0.928, 1.82 | Measured loss from `ext2` |
| `SIG_PH0` | 5 mrad | Phase noise floor per node-map point |
| `DRIFT` | 0.0014 | Phase drift as a fraction of accumulated phase (from the two 115 kHz sweeps in session 2) |
| `SIG_LNA` | 0.007 | Amplitude noise (0.7 %) |
| `SIG_LNZ` | 0.02 | $Z_\text{in}$ noise (2 %) in log magnitude and phase |
| `CAL_TOL` | 5 mrad | A node-0 calibration file further than this from the skew model is replaced by the model |
| `ZIN_T` | dict | The two $Z_\text{in}$ estimates from `reflection_testing.py`: (best, 16 %, 84 %) |
| `T_GRID` | 0.25 … 1.25 | Disorder levels simulated |
| `N_SYN_BLOCK` | 25 (env. variable) | Synthetic node maps per level (the slow part; set `N_SYN_BLOCK=5` for a quick test) |
| `N_SYN_DISP` | 200 | Random lines per level for the dispersion scatter |
| `F_GRID` | 6000 points, 1–147 kHz | Grid for locating simulated phase points |
| `rng` | seed 7 | Fixed seed: reproducible results |

`loss(f)` is the measured loss model.

### Output folder and log (lines 79–103)

`Tee` writes all printing to `ext3_results.txt` as well. `wrap(x)` maps phases into $(-\pi, \pi]$ so phase residuals never jump by $2\pi$.

### Shared tools (lines 106–161)

- **`fit_phasors(path)`** — identical to the other scripts (FFT peak → interpolation → grid refinement → sine fit); see `ext2_loss_analysis.md`.
- **`line_nodes(f, L, Cn, RT)`** — the transfer-matrix model, walking back from the load (set $V_{40} = 1$; current through $R_T$ and the end capacitor; alternately series step $V_{i-1} = V_i + I(R + i\omega L_{i-1})$ and shunt step $I \leftarrow I + i\omega C_{i-1}V_{i-1}$). Returns all node voltages relative to node 0, and $Z_\text{in}$. The measured loss is always included.
- **`blocks_to_line(Lb, Cb)`** — expands 10 block values into a full line: each inductor takes its block's $L$; each interior node capacitor takes the $C$ of the block it belongs to; the two end nodes get half their block's $C$.
- **`random_line(t)`** — component-level disorder exactly as in `reflection_testing.py`: 40 inductors within ±20t %, 43 capacitors within ±10t %, with the two series pairs at the ends combined.

### 1. Node map (lines 164–299)

**Loading (lines 166–178).** Every node-map CSV whose name matches `F`/`L` + kHz + `-` + node, is not excluded, and whose node is a multiple of 4 (a hoop). For each: $H = P_2/P_1$ (node voltage relative to node 0) and $Z_\text{in}$. A `sweep` label (session, nominal kHz, true kHz) groups files from one frequency sweep — the true frequency is used because some names are wrong (F130 was really 115 kHz; "5" is 5.852 kHz).

**Channel calibration (lines 180–192).** With both probes on node 0, $H$ should be exactly 1; in practice the two scope channels differ slightly in gain and timing. Per session:

- **gain** = median $|H|$ of all node-0 files;
- **timing skew** $\tau$ = median of $\arg H/(2\pi f)$, because a fixed time delay gives a phase proportional to frequency;
- for each sweep, the calibration is that sweep's own node-0 file if it agrees with the model gain·$e^{i2\pi f\tau}$ to within 5 mrad; otherwise the model (this replaced the bad F30-0 file, which was 16 mrad off);
- every $H$ is divided by its calibration (`Hc`).

All frequencies are used here (more node-0 files → a better skew); only afterwards are the sweeps above 45 kHz dropped. Results: skew 2.23 ns (session 2), 4.40 ns (session 3).

**Bookkeeping (lines 196–206).**

- `rtkey` labels which termination each point had: `as2` (session 2, not recorded → fitted), `as3` (session 3, measured), `bs3` (session 3, 20 kHz sweep, nodes ≥ 20 → fitted).
- `dat` = all points except node 0 (node 0 is the reference, $H = 1$ by definition).
- **Phase error per point:** $\sigma_\phi = \sqrt{(5\,\text{mrad})^2 + (0.0014\,\phi_\text{tot})^2}$, where $\phi_\text{tot} = k \cdot \text{node}$ is the accumulated phase, with $k = 2\arcsin(\pi f\sqrt{LC})$ from the dispersion relation. Points far along the line, with more accumulated phase, are allowed more drift.
- `sweeps` = mean $Z_\text{in}$ of each sweep (one $Z_\text{in}$ data point per sweep).

**`model_data` and `resid` (lines 209–231).** For given block values and $R_T$s, the model gives $H$ at every measured (frequency, node) and $Z_\text{in}$ for every sweep. Residuals, each divided by its uncertainty so they are in units of σ:

| Residual | Divided by |
|---|---|
| log amplitude ratio, $\text{Re}\ln(H_\text{meas}/H_\text{model})$ | `SIG_LNA` |
| phase difference, $\text{Im}\ln(\cdot)$, wrapped | `SPH` (per point) |
| $Z_\text{in}$ log magnitude ratio | `SIG_LNZ` |
| $Z_\text{in}$ phase difference | `SIG_LNZ` |

Parameters: for the **block** model, 10 log-deviations of $L$ and 10 of $C$ from the nominal values (so $L_b = L_\text{nom}e^{x_b}$), plus the free $R_T$s; for the **uniform** model, one $L$ and one $C$ deviation plus the free $R_T$s.

**`fit` (lines 234–241).** `least_squares` with bounds (log deviations within ±0.5, i.e. about ±40 %; $R_T$ 20–2000 Ω). Returns parameters, the unscaled covariance $(J^\mathsf{T}J)^{-1}$, $\chi^2$ and degrees of freedom.

**`block_spread` (lines 244–248).** Converts block values into $\ln\sqrt{LC}_b = \tfrac12(x_{L,b} + x_{C,b})$, and returns

- the **observed** spread: standard deviation of the 10 values;
- the **fit noise**: rms of their individual uncertainties, from the covariance (including the $L$–$C$ correlation);
- the values themselves.

**Uniform vs block (lines 251–262).** Both models are fitted to the data; the **F-test** asks whether the 18 extra block parameters improve $\chi^2$ more than chance would:

$$F = \frac{(\chi^2_u - \chi^2_b)/(\nu_u - \nu_b)}{\chi^2_b/\nu_b}$$

Result: uniform $\chi^2_\nu = 43.2$, block 11.5, $p = 2.8\times10^{-26}$ — **the line is significantly non-uniform**. The covariance is scaled by $\chi^2_\nu$ before computing the spread. Printed: fitted $R_T$s, the 10 block deviations, observed spread 5.10 % (fit noise 1.41 %).

**Synthetic calibration (lines 264–285).** The block spread is not directly $\sigma_{\sqrt{LC}}$ (a block averages 4 sections, and fit noise adds spread), so it is **calibrated by simulation**. For each $t$ in `T_GRID`, `N_SYN_BLOCK` times:

1. make a random component-level line;
2. compute $H$ and $Z_\text{in}$ at **exactly** the measured frequencies, nodes and $R_T$s;
3. add noise with the same σs as the data;
4. fit it with the block model exactly as the data were;
5. record its block spread.

**`infer_t` (lines 288–292).** Same rule as in `reflection_testing.py`: the best $t$ is where the median curve equals the measured value; the range is where the 84 % and 16 % curves do.

Result: **$t = 0.63$ (0.45–1.03)** — the widest range of the four, because blocks of 4 average out much of the component-level disorder.

### 2. Dispersion scatter (lines 301–337)

**Measured scatter.** Task 2.6 phase points (`parity_ok` only) are fitted with $f_n = f_c\sin(n\pi/80)$; the rms residual is **222 Hz**. The visual straight-line bounds alone would give about 45 Hz: each half-range `df_n` is treated as a uniform uncertainty, standard deviation `df_n/√3`.

**`scatter_of_line(L, Cn)`.** For one random line with the Task 2.6 termination:

1. phase lag of $V_{40}$ on `F_GRID`, unwrapped;
2. crossings of $n\pi$ for every measured $n$, linearly interpolated (returns NaN if one is missing);
3. **add the visual-bound noise** to each frequency, so simulated and measured scatter include the same measurement noise;
4. refit $f_c$ and return the rms scatter.

The fitted $f_c$ absorbs any shift of the **average** $\sqrt{LC}$; only the random scatter is compared.

**Monte Carlo.** 200 lines per level (50 at $t = 0$, which has only the visual noise). Medians: 48 Hz at $t = 0$, rising to 515 Hz at $t = 1.25$. Inferred: **$t = 0.62$ (0.53–0.76)**.

### 3. Termination test (lines 339–361)

**Question:** do the $Z_\text{in}$ swings come from the far end (the termination) or from inside the line?

For each of the three terminations: $Z_\text{in}$ from every CSV; the uniform lossy line with that termination at the same frequencies; leftover $\ln|Z_\text{meas}/Z_\text{uniform}|$.

For each pair of terminations, separately for $n = 1$–19 (far end still visible) and $n = 20$–31 (near cut-off, where the far-end echo is attenuated away), it prints:

- the **correlation** of the two leftover patterns;
- their **rms difference**;
- the rms swing itself, for scale.

Result: near cut-off, correlation **+1.00** and rms difference 0.01–0.02 against a swing of 0.44. **The pattern is identical whatever the load, so it is generated inside the line.** At lower $n$ the correlations are 0.95–0.99: the far end still contributes a little.

### 4. Comparison of all estimates (lines 363–379)

- Each estimate's uncertainty is **half its 16–84 % range** (symmetrising the asymmetric ranges; floor 0.001).
- **Weighted mean**: $\bar t = \sum w_i t_i / \sum w_i$ with $w_i = 1/\sigma_i^2$; error $1/\sqrt{\sum w_i}$.
- **Consistency**: $\chi^2 = \sum(t_i - \bar t)^2/\sigma_i^2$ with $N - 1 = 3$ degrees of freedom, and its $p$-value. $p > 0.05$ → consistent with one disorder level.
- Prints each estimate as $t$ and as $\sigma_{\sqrt{LC}}$, the weighted mean, and the note that the two $Z_\text{in}$ estimates share model ingredients.

Result: **$\bar t = 0.60 \pm 0.07$, i.e. $\sigma_{\sqrt{LC}} = 3.9 \pm 0.4$ % per component; $\chi^2 = 0.1$ for 3 dof, $p = 0.99$.**

### Plots (lines 381–428)

- **`ext3_disorder_estimates.png`** (three panels):
  1. node map — simulated block spread against $t$ (median and 16–84 % band) with the measured value;
  2. dispersion — simulated scatter against $t$ with the measured 222 Hz;
  3. all four $t$ estimates with their ranges, the weighted mean and its band, and a secondary top axis in % spread of $\sqrt{LC}$.
- **`ext3_termination_test.png`** — leftover swings against frequency for the three terminations; they lie on top of each other near cut-off.

---

## Things to be aware of

- **Hand-copied inputs:** `Z0`, `RT_26`, `LOSS_A`, `LOSS_B`, `ZIN_T`, `DRIFT`. If an earlier script is rerun with changes, update these.
- **Model assumptions** in every simulation: uniform, independent component spreads with the fixed 2 : 1 ratio of the $L$ and $C$ tolerances; identical loss in every inductor.
- $p = 0.99$ is suspiciously good: the symmetrised Monte Carlo ranges are probably conservative.
- The node-map estimate is the least precise because blocks of 4 average the disorder and only data below 45 kHz can be used.
- Results are reproducible (fixed seed); `N_SYN_BLOCK` and `N_SYN_DISP` change the precision of the bands, not the method.

## Running it

After the other two scripts, from the `Part 3 - Extension` folder:

```
python ext3_disorder_analysis.py
```

For a quick test with fewer synthetic node maps (Windows PowerShell):

```
$env:N_SYN_BLOCK=5; python ext3_disorder_analysis.py
```
