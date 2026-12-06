# `ext2_loss_analysis.py` — measuring the loss of the line

**Run order:** this is the **first** of the three final scripts (`ext2_loss_analysis.py` → `reflection_testing.py` → `ext3_disorder_analysis.py`). Its result, the loss model $R(f)$, is copied by hand into the other two.

## What it does, in one paragraph

Ideal inductors and capacitors store energy and give it back; they never dissipate it, **however much their values vary between sections**. So the fraction of input power that reaches the load, the efficiency $\eta = P_\text{out}/P_\text{in}$, depends only on the losses, not on the disorder. The script measures $\eta$ at 20 phase-point frequencies for three terminations, then (a) fits nine candidate loss mechanisms to it and (b) inverts $\eta$ point by point to get a "measured" loss resistance per inductor at each frequency, which the mechanisms are then fitted to directly.

## Inputs

| Folder | Files | Termination $R_T$ (measured) |
|---|---|---|
| `matched_termination_control_data/` | `M-N<n>.CSV` | 142.8 Ω |
| `Termination=75_data/` | `T75-N<n>.CSV` | 70.6 Ω |
| `Termination=300_data/` | `T300-N<n>.CSV` | 299.8 Ω |

Each CSV is one scope capture: column 0 = time, columns 1–3 = channels C1 (node 0), C2 (node 40), C3 (input BNC, before the 100 Ω resistor). `<n>` in the file name is the phase-point number.

## Outputs

A new folder `ext2_output/run_<date>_<time>/` each run, containing:

| File | Contents |
|---|---|
| `ext2_results.txt` | Everything printed to the console (a copy of the log) |
| `ext2_efficiency.csv` | One row per capture: termination, $n$, $f$, $\eta$, $|Z_\text{in}|$, generator EMF |
| `ext2_measured_R.csv` | Measured $R(f)$ per frequency: mean and standard error over the three terminations |
| `ext2_loss_models.png` | $\eta$ against frequency for each termination, with all nine fitted models |
| `ext2_loss_resistance.png` | Measured $R(f)$ points with each mechanism fitted directly to them |

---

## Section by section

### Docstring (lines 1–34)

States the physical idea (power balance), the list of candidate mechanisms with their frequency scaling, and the input and output folders. Worth reading first.

### Settings (lines 45–76)

| Name | Value | Meaning |
|---|---|---|
| `SETS` | dict | Data folder → (label, measured $R_T$ in Ω, lead resistance **not yet** subtracted) |
| `LEAD` | 0.03 Ω | Multimeter lead resistance, subtracted from every resistance reading |
| `R_IN` | 99.6 Ω | Board input resistor, used to get the input current |
| `R_LINE_DC` | 20.0 Ω | DC resistance node 0 → node 40 (all 40 inductors in series) |
| `R_GEN` | 50 Ω | Generator output resistance (only for the EMF check) |
| `SQRT_LC` | 2.1141 µs | $\sqrt{LC}$ from the dispersion fit, $1/(\pi f_c)$ with $f_c = 150.57$ kHz |
| `Z0_SCAN` | 125, 135, 145 Ω | $Z_0 = \sqrt{L/C}$ is not known well here, so every fit is repeated at three values to check robustness; 135 Ω (`z_mid`) is used for the plots and the $R(f)$ inversion |
| `R_DC` | $(20.0 - 0.03)/40 = 0.499$ Ω | DC copper resistance **per inductor** |
| `R_DC_ERR` | 0.1/40 Ω | Assumed ±0.1 Ω multimeter uncertainty on the 20 Ω reading, per inductor |
| `F0` | 100 kHz | Reference frequency, so fitted coefficients are "ohms at 100 kHz" |

**`MODELS`** is the heart of the script. Each entry is

```
name: (k, R(f, a), tanδ(a), description)
```

- `k` — number of fitted parameters;
- `R(f, a)` — series loss resistance per inductor as a function of frequency and the parameter vector `a`; always $R_\text{DC}$ plus extra terms;
- `tanδ(a)` — capacitor loss tangent (zero except in the two "dielectric" models);

| Model | $R(f)$ | Physical mechanism |
|---|---|---|
| Copper only | $R_\text{DC}$ | No frequency dependence (0 parameters — a baseline) |
| Copper + skin | $R_\text{DC} + a\sqrt{f/F_0}$ | Skin effect, high-frequency limit |
| Copper + hysteresis | $R_\text{DC} + a\,(f/F_0)$ | Core hysteresis |
| Copper + eddy | $R_\text{DC} + a\,(f/F_0)^2$ | Core eddy currents (or winding proximity effect) |
| Copper + dielectric | $R_\text{DC}$, shunt $G = \omega C\tan\delta$ | Capacitor dielectric loss |
| Hysteresis + eddy | $R_\text{DC} + a f + b f^2$ | Classic core-loss split |
| Skin + eddy | $R_\text{DC} + a\sqrt f + b f^2$ | Winding + core (best fit) |
| Steinmetz | $R_\text{DC} + A\,(f/F_0)^p$ | Empirical power law, exponent free |
| Hyst. + eddy + dielectric | $R_\text{DC} + a f + b f^2$, plus $\tan\delta$ | Everything at once |

`X0` holds starting guesses for the fit parameters by number of parameters.

### Output folder and log (lines 78–101)

Creates the time-stamped run folder. The `Tee` class duplicates everything `print`ed to both the console and `ext2_results.txt`, so the results file is an exact record of the run. The first lines printed are the per-inductor $R_\text{DC}$ and the lead-corrected terminations.

### `fit_phasors(path)` (lines 105–126)

Turns one CSV into a precise frequency and three complex amplitudes (phasors). Shared, identical, by all three scripts.

1. **Read and centre time.** Subtracting the mean time makes the sine and cosine columns in the later fit nearly uncorrelated, which keeps the fit well conditioned.
2. **Rough frequency from an FFT** of channel 1: the trace is multiplied by a Hann window (reduces spectral leakage), zero-padded to 8× its length (finer frequency grid), and the peak bin is found.
3. **Parabolic interpolation** on the log-magnitude of the peak and its two neighbours, $f = (k + \tfrac12\frac{a - c}{a - 2b + c})\,\Delta f$, refines the peak position to a fraction of a bin.
4. **Grid refinement.** Three passes, each searching 41 frequencies within ±0.2 %, ±0.02 % and ±0.002 % of the current best value, picking the one that minimises the sum of squared residuals of a sine fit. This finds the frequency to about 1 part in $10^6$.
5. **Linear least-squares sine fit** at that frequency for each channel, with design matrix columns $[\sin\omega t,\ \cos\omega t,\ 1]$. The constant soaks up any DC offset.
6. **Return** `f` and, per channel, `complex(sin coefficient, cos coefficient)`.

*Phasor convention.* For $v = s\sin\omega t + c\cos\omega t$, the standard phasor is $V = c - is$. The code returns $s + ic = i\,V$. Every phasor carries the same factor $i$, so it cancels in every ratio ($V_{40}/V_0$, $Z_\text{in}$) and in every product $V I^*$ used for power. No result depends on the convention.

### `line(f, L, Cn, Rf, RT, tand)` (lines 129–142)

The lumped-line model, computed with the transfer-matrix method by **walking backwards from the load**:

1. `V[:, 40] = 1` — set the output voltage to 1 (the circuit is linear, so everything is rescaled later).
2. Current into the last node: through the load, $V_{40}/R_T$, plus through the end capacitor, $Y(C_{40})V_{40}$. (`np.isinf(RT)` allows an open circuit.)
3. Loop $i = 40 \to 1$:
   - **series step** (inductor $i-1$): $V_{i-1} = V_i + I\,(R + i\omega L_{i-1})$;
   - **shunt step** (capacitor at node $i-1$): $I \leftarrow I + Y(C_{i-1})V_{i-1}$.
4. Return `V / V[:, [0]]` (every node voltage relative to the input, so `V[:, 40]` is the transmission $H = V_{40}/V_0$) and `V[:, 0] / I` (the input impedance $Z_\text{in}$).

The shunt admittance is $Y = i\omega C(1 - i\tan\delta) = i\omega C + \omega C\tan\delta$. All frequencies are computed at once as arrays.

### `uniform(z0)` (lines 145–149)

Builds component values for an ideal uniform line from $\sqrt{LC}$ and $Z_0 = \sqrt{L/C}$:

$$L = \sqrt{LC}\cdot Z_0, \qquad C = \frac{\sqrt{LC}}{Z_0}$$

41 node capacitances, with the two ends set to $C/2$ (two capacitors in series on the board).

### 1. Data and efficiency (lines 152–167)

For every CSV in the three folders:

- $n$ from the file name (`N(\d+)`), phasors $P_1, P_2, P_3$ from `fit_phasors`;
- input current $I_0 = (P_3 - P_1)/R_\text{IN}$;
- input power $P_\text{in} = \tfrac12\text{Re}(P_1 I_0^*)$;
- output power $P_\text{out} = \tfrac12|P_2|^2/(R_T - \text{lead})$;
- efficiency $\eta = P_\text{out}/P_\text{in}$;
- also $|Z_\text{in}| = |P_1/I_0|$ and the generator EMF $|P_3 + 50\,I_0|$ (a check: it should be constant).

Saved to `ext2_efficiency.csv`; printed as an $n$ × termination table, with the EMF mean and range.

### 2. Fitting the loss models (lines 170–219)

**`eta_model(f, z0, Rf, rt, tand)`** computes the model efficiency of a uniform line with loss `Rf`. With $V_0 = 1$, $P_\text{in} \propto \text{Re}(V_0 I_0^*) = \text{Re}(1/Z_\text{in}^*)$ and $P_\text{out} \propto |V_{40}|^2/R_T$; the factors of ½ cancel.

**`fit_model(name, z0)`**:

- residual for every data point: $\ln(\eta_\text{meas}/\eta_\text{model})$, i.e. a **fractional** misfit. This weights the small efficiencies near cut-off (0.005) as much as the large ones at low frequency (0.8) — otherwise only the low-frequency points would matter;
- `least_squares` with all parameters bounded at $\ge 0$ (negative loss is unphysical);
- parameter errors from the Jacobian, $\sqrt{\text{diag}[(J^\mathsf{T}J)^{-1}]\cdot\chi^2/\nu}$, i.e. scaled by the residual variance because the points have no individual error bars;
- models with no parameters (copper only) just return their residuals.

The main loop fits every model at every $Z_0$ in `Z0_SCAN` and stores the parameters, errors and **rms residual** (the comparison statistic: rms 0.22 means the model is typically 22 % off in $\eta$).

**Printed:**

- for each $Z_0$, the models sorted best-first with $k$, rms and fitted parameters;
- the Steinmetz exponent $p$ (mean over $Z_0$ values ± fit error ± half the spread over $Z_0$);
- the hysteresis-vs-eddy split at 100 kHz;
- a reminder that an $f^2$ term cannot distinguish core eddy currents from the winding proximity effect.

### 2b. "Measured" $R(f)$ (lines 221–272)

**Inversion.** For each capture separately, `brentq` (a bracketing root finder) finds the single constant $R$ between 0 and 60 Ω for which the uniform model reproduces the measured $\eta$ exactly. Because $\eta$ falls monotonically as $R$ rises, the root is unique. This gives $R$ at that frequency **without assuming any frequency dependence**. Captures with no root in range are skipped.

**Combination.** The three terminations give three values of $R$ per frequency, combined as mean ± standard error ($s/\sqrt3$). Saved as `ext2_measured_R.csv` and printed.

**Direct mechanism fits.** Every model is fitted to these points with `curve_fit`:

- the DC multimeter point ($f = 0$, $R_\text{DC} \pm R_\text{DC,err}$) is added, anchoring the curves at zero frequency;
- the weights are the standard errors, with a floor of 0.02 Ω so that a few accidentally tiny errors don't dominate;
- `R_equiv` converts any dielectric loss into its equivalent series resistance, $R_\text{eq} = G Z_0^2 = \omega\sqrt{LC}\,Z_0\tan\delta$, so all mechanisms live on the same axis;
- printed: rms (in Ω per inductor) and parameters, sorted best-first.

### 3. Plots (lines 274–326)

- **`ext2_loss_models.png`** — three panels (one per termination), log efficiency against frequency, measured points in black, every model as a line (solid for the five single mechanisms, dashed for combinations), legend with $k$ and rms.
- **`ext2_loss_resistance.png`** — measured $R$ for each termination (grey), their mean ± s.e. (black diamonds), the DC point (star), and each mechanism's direct fit, legend with rms in Ω.

### End (lines 328–332)

Lists the saved files and restores normal printing.

---

## Results it produced (run 2026-12-05 17:13)

- Generator EMF constant (1.98–1.99 V).
- Best models: skin + eddy, hysteresis + eddy and Steinmetz ($p = 1.79 \pm 0.13$), all rms ≈ 0.22; copper + eddy alone 0.226. Single non-$f^2$ mechanisms are clearly worse (0.29–0.41); copper only 2.19.
- Measured $R$: 0.62 Ω at 5.9 kHz → 5.9 Ω at 141 kHz. Direct fits: skin + eddy best (rms 0.26 Ω).
- **Adopted loss model** (copied into the other two scripts as `LOSS_A`, `LOSS_B`):

$$R(f) = 0.499 + 0.928\sqrt{f/100\ \text{kHz}} + 1.82\,(f/100\ \text{kHz})^2\ \ \Omega$$

## Things to be aware of

- The inversion uses $Z_0 = 135$ Ω, but `reflection_testing.py` later fits $Z_0 = 126 \pm 12$ Ω. The `Z0_SCAN` results show the loss conclusions don't change over 125–145 Ω.
- The inversion assumes a **uniform** line, so disorder leaves small bumps in the measured $R$ around 100–130 kHz.
- The Steinmetz exponent depends on the weighting (1.79 from $\eta$, about 1.33 from the $R$ points) — quote it as a systematic range.
- If you change anything here, update `LOSS_A` and `LOSS_B` in the other two scripts by hand.

## Running it

From the `Part 3 - Extension` folder:

```
python ext2_loss_analysis.py
```
