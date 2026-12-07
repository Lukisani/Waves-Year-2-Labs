# `reflection_testing.py` — the $Z_\text{in}$ swings and the disorder they imply

**Run order:** **second** of the three final scripts (`ext2_loss_analysis.py` → `reflection_testing.py` → `ext3_disorder_analysis.py`). It uses the loss measured by `ext2`, and its results ($Z_0$, the Task 2.6 $R_T$, and two disorder estimates) are copied by hand into `ext3`.

## What it does, in one paragraph

For an ideal uniform line, $Z_\text{in} = R_T$ at every phase point; the measured $Z_\text{in}$ swings from about 95 to 657 Ω. The script builds a **reference**: a uniform line with the measured loss and the right $Z_0$ and $R_T$. It then measures how far the data deviate from that reference with one number, the swing measure $S$, with a full uncertainty. Finally, a **Monte Carlo** simulates many lines with randomly varying components at several disorder levels $t$, computes $S$ for each in exactly the same way, and finds which disorder level reproduces the measured $S$. This is done for two independent datasets.

## Inputs

| Input | What | $R_T$ |
|---|---|---|
| `task26_phase_points.csv` | Dataset **A**: Task 2.6 phase points (from the Task 2.6 analysis): columns `n`, `f_n`, `df_n`, `Zin_ohm`, `Zin_deg`, `parity_ok` | not recorded → **fitted** |
| `matched_termination_control_data/` | Dataset **B**: session-3 matched control, 20 phase points | 142.8 Ω measured |
| `Termination=75_data/`, `Termination=300_data/` | The other two terminations, used **only** to fit $Z_0$ | 70.6, 299.8 Ω |

## Outputs

`reflection_output/run_<date>_<time>/` containing `reflection_results.txt` (the console log) and `reflections.png`.

---

## Section by section

### Docstring (lines 1–33)

The plan of the script: datasets A and B, the three steps (reference, $S$, Monte Carlo) and the outputs.

### Settings (lines 46–72)

| Name | Value | Meaning |
|---|---|---|
| `TERM_DIRS` | dict | Termination folders and their measured $R_T$, for the $Z_0$ fit |
| `LEAD` | 0.03 Ω | Lead resistance, subtracted from every $R_T$ |
| `N` | 40 | Number of sections |
| `SQ` | 2.1141 µs | $\sqrt{LC}$ from the dispersion fit |
| `R_IN` | 99.6 Ω | Input resistor (for $Z_\text{in}$ from the CSVs) |
| `RT_MATCHED` | 142.77 Ω | Matched termination, lead subtracted |
| `R_DC` | 0.499 Ω | DC resistance per inductor |
| `LOSS_A`, `LOSS_B` | 0.928, 1.82 | **Measured loss** from `ext2`: $R = R_\text{DC} + A\sqrt{f/100\text{k}} + B(f/100\text{k})^2$ |
| `F_FIT_MAX` | 60 kHz | Only phase points below this are used to fix $Z_0$ and the Task 2.6 $R_T$ |
| `T_LEVELS` | 0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0 | Disorder levels simulated |
| `N_MC` | 150 | Random lines per disorder level |
| `N_BOOT` | 5000 | Bootstrap resamples |
| `F_GRID` | 5000 points, 1–147 kHz | Frequency grid on which simulated lines' phase points are searched |
| `rng` | seed 1 | Fixed random seed, so runs are reproducible |

`loss(f)` is the measured loss model as a function.

### Output folder and log (lines 74–95)

Same `Tee` arrangement as the other scripts: everything printed also goes to `reflection_results.txt`.

### `response(f, L, Cn, Rser, RT)` (lines 99–114)

The line model, written **literally as a product of ABCD matrices**, carried as four arrays $A, B, C, D$ (one value per frequency):

- start with the identity ($A = D = 1$, $B = C = 0$);
- for each section $i$: multiply by the shunt matrix $\begin{pmatrix}1&0\\ i\omega C_i&1\end{pmatrix}$, then by the series matrix $\begin{pmatrix}1&R+i\omega L_i\\0&1\end{pmatrix}$;
- finally multiply by the shunt matrix of the last node capacitor $C_{40}$;
- `mul(...)` is just 2×2 matrix multiplication written out element by element.

Returns

$$Z_\text{in} = \frac{A R_T + B}{C R_T + D}, \qquad H = \frac{V_{40}}{V_0} = \frac{R_T}{A R_T + B}$$

(The other two scripts compute the same thing by walking backwards from the load; this one needs only the two end quantities, so the matrix product is simpler.)

### `uniform_line(z0)` (lines 117–120)

Ideal component values, $L = \sqrt{LC}\,Z_0$ and $C = \sqrt{LC}/Z_0$, with $C/2$ at both ends.

### `disordered_line(z0, t)` (lines 123–131)

One random line at disorder level $t$:

- 40 inductors, each $L(1 + u)$ with $u$ uniform in $[-0.20t, +0.20t]$ (rated tolerance ±20 %);
- **43** capacitors, each $C(1 + u)$ with $u$ uniform in $[-0.10t, +0.10t]$ (rated ±10 %): 39 interior ones plus **two at each end in series**, combined as $1/(1/C_a + 1/C_b)$, exactly like the board.

$t = 1$ is the full rated tolerance; $t = 0$ is the uniform line.

### `phase_points(L, Cn, RT, ns)` (lines 134–149)

Finds where a (simulated) line's phase points are — they move when the components vary, so they must be located for each line, as in the experiment:

1. compute $H(f)$ on `F_GRID`; the phase lag is $-\text{unwrap}(\arg H)$ (unwrapping removes the $2\pi$ jumps so the lag grows smoothly with frequency);
2. for each requested $n$, find the first grid interval where the lag crosses $n\pi$ (sign change of lag $- n\pi$) and interpolate linearly inside it;
3. evaluate $Z_\text{in}$ at those frequencies.

Returns the $n$ values found, their frequencies and $Z_\text{in}$.

### `fit_phasors(path)` (lines 153–174)

Identical to the other scripts: FFT peak with Hann window and zero padding → parabolic interpolation → three-stage grid refinement → linear sine fit per channel. See `ext2_loss_analysis.md` for the step-by-step explanation and the phasor convention.

### Loading the data (lines 177–193)

- **Dataset A:** reads `task26_phase_points.csv`, drops rows without $Z_\text{in}$ (the missing-C3 points), keeps rows with `parity_ok` (output in/out of phase as expected for that $n$), and builds complex $Z_\text{in} = |Z|e^{i\phi}$. `RT=None` marks that $R_T$ must be fitted.
- **Terminations:** for every CSV in the three termination folders, $Z_\text{in} = P_1/[(P_3 - P_1)/R_\text{IN}]$, with $n$ from the file name; stored per folder with its lead-corrected $R_T$.
- **Dataset B:** the matched-termination entry of that dictionary.

### 1. Fitting $Z_0$ (lines 196–210)

**Why:** with one termination, a wrong $Z_0$ can be compensated by a wrong $R_T$ (they are degenerate). With three different, *measured* terminations only one $Z_0$ fits all of them.

**`z0_resid(x)`:** for every termination, the points below 60 kHz (where the line is nearly transparent and the model is most reliable), residual $\ln(Z_\text{meas}/Z_\text{model})$ for the uniform lossy line. Both real part (log magnitude ratio) and imaginary part (phase difference) are used.

`least_squares` fits the single parameter $Z_0$; its error comes from the Jacobian, scaled by the residual variance. Result: **$Z_0 = 126.1 \pm 11.5$ Ω**.

### `fit_reference(ds)` (lines 213–224)

Returns $(Z_0, \delta Z_0, R_T, \delta R_T)$ for a dataset:

- dataset B: $R_T$ measured; its error is taken as 0.1 Ω;
- dataset A: $R_T$ fitted to the points below 60 kHz with $Z_0$ fixed, same log residuals → **$R_T = 176.4 \pm 16.8$ Ω**.

Fitting $R_T$ is valid because the high-frequency swings do not depend on $R_T$ (shown by the termination test in `ext3`), so a fitted $R_T$ can't absorb them.

### `S_of(Zmeas, f, z0, rt)` (lines 227–229)

The swing measure:

$$S = \sqrt{\frac1N\sum_n \left[\ln\frac{|Z_{\text{meas},n}|}{|Z_{\text{ref},n}|}\right]^2}$$

with $Z_\text{ref}$ the uniform lossy line **at the same frequencies**. Using the lossy reference removes the smooth loss trend, so $S$ is the part of the swings that loss and $R_T$ can't explain.

### 2. $S$ and its uncertainty (lines 232–251)

For each dataset:

1. reference parameters from `fit_reference`;
2. $S$ from the data;
3. **bootstrap**: resample the phase points with replacement 5000 times, recompute $S$ each time; the standard deviation is the statistical error;
4. **$R_T$ error**: $\tfrac12|S(R_T + \delta R_T) - S(R_T - \delta R_T)|$;
5. **$Z_0$ error**: the same with $Z_0 \pm \delta Z_0$;
6. combined in quadrature, $\delta S = \sqrt{\delta_\text{boot}^2 + \delta_{R_T}^2 + \delta_{Z_0}^2}$.

It also prints the **old definition**, rms of $\ln(|Z|/R_T)$, for comparison with earlier lab-book entries.

Results: **A: $S = 0.334 \pm 0.040$; B: $S = 0.357 \pm 0.053$**.

### 3. Monte Carlo (lines 253–289)

For each dataset and each disorder level $t$:

1. make a random line (`disordered_line`) with the dataset's $Z_0$;
2. locate its phase points for the same $n$ values as the data, with the dataset's $R_T$ and the measured loss;
3. skip the line if fewer than 80 % of the phase points were found (rare; very disordered lines near cut-off);
4. compute $S$ against the **same uniform reference** as for the data;
5. repeat 150 times ($t = 0$ needs only one, since there is no randomness); keep the first line as an example for the plot.

**Printed table per dataset:** $t$, the corresponding $\sqrt{LC}$ spread per component ($\sigma = \tfrac12\sqrt{(0.20t)^2 + (0.10t)^2}/\sqrt3 = 6.45\,t\ \%$), the median $S$, its 16–84 % range, and the fraction of simulated lines with $S$ at least as large as measured.

**Inference:**

- best $t$: where the **median** curve equals the measured $S$ (linear interpolation between levels);
- range: where the **84 %** curve equals it (lower $t$) and where the **16 %** curve equals it (upper $t$). This range reflects that our board is one random realisation of many possible boards.

Results: **A: $t = 0.61$ (0.51–0.73); B: $t = 0.57$ (0.46–0.72)**, i.e. about 3.7–3.9 % spread of $\sqrt{LC}$ per component.

### Plot `reflections.png` (lines 291–330)

- **Left:** measured $|Z_\text{in}|$ at the phase points for both datasets (solid), the uniform lossy reference **evaluated only at the same frequencies** (dashed squares — a continuous curve would be misleading because it would show the swings between phase points), and two example random lines at $t = 0.5$ and $t = 1$.
- **Right:** Monte Carlo median $S$ against $t$ with the 16–84 % band for each dataset, the measured $S$ ± error as horizontal bands, and the inferred $t$ and range as vertical lines and bands.

---

## Values passed on to `ext3_disorder_analysis.py` (by hand)

| Here | In `ext3` |
|---|---|
| $Z_0 = 126.1$ Ω | `Z0` |
| Task 2.6 $R_T = 176.4$ Ω | `RT_26` |
| Best $t$ and 16–84 % range, both datasets | `ZIN_T` |

## Things to be aware of

- Datasets A and B share the loss model, $Z_0$ and $\sqrt{LC}$, so their two disorder estimates are not fully independent.
- The Task 2.6 $R_T$ (176 Ω) is higher than expected (~150 Ω); it barely affects $S$ ($\delta_{R_T} \approx 0.002$).
- Results are reproducible because of the fixed seed; more `N_MC` lines would smooth the bands, not change the method.

## Running it

After `ext2_loss_analysis.py`, from the `Part 3 - Extension` folder:

```
python reflection_testing.py
```
