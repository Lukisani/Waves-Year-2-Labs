"""
Task 2.6 - Phase points of the lumped transmission line (Lissajous method).

For every frequency at which the Lissajous figure became a straight line, two
CSVs were saved: the lower (version 1) and upper (version 2) ends of the
frequency range over which the line looked straight. File names:

    26-<iteration>_<version>.CSV      e.g. 26-1_2.CSV = iteration 1, upper bound

Channels: C1 = node 0 (V_in), C2 = node 40 (V_out),
          C3 = generator signal at the board's input BNC (optional).

What this script does
---------------------
1. Fits every CSV: a joint sine fit to C1 and C2 with a shared frequency, giving
   f, both amplitudes and the phase lag of V_out behind V_in (with fit
   uncertainties). If C3 was saved, its amplitude and phase are fitted too and
   used to work out the input impedance of the line at node 0 and the
   generator's open-circuit amplitude.
   -> task26_file_fits.csv          (one row per file; reused for Task 2.7)

2. Combines the two bounds of each iteration into one phase point n
   (in/out of phase, f_n +- half-range, interpolated f_n, amplitudes, k_n).
   -> task26_phase_points.csv

3. Fits the lumped-line dispersion f_n = f_c sin(n pi / 80) to get the
   cut-off frequency, sqrt(LC) and the low-frequency speed, and compares them
   with the values from the nominal components.

4. Figures:
     task26_lissajous_gallery.png   Lissajous figures for a selection of n
     task26_frequency_vs_n.png      f_n vs n with the theory curves
     task26_amplitudes.png          V_in, V_out (and generator) vs frequency

Every run writes into a NEW folder  <OUTPUT_DIR>/run_<date>_<time>/,
so earlier results are never overwritten. Everything printed is also saved to
task26_results.txt in that folder.
"""
import re
import sys
import glob
import os
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import least_squares, curve_fit

# ============================================================== settings
# Folders: the script is assumed to sit in the same folder as these two.
BASE = os.path.dirname(os.path.abspath(__file__))   # the folder this script is in

DATA_DIR = os.path.join(BASE, "Task 2.6", "Task 2.6 data_input")
OUTPUT_DIR = os.path.join(BASE, "Task 2.6", "Task 2.6 data_output")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.chdir(OUTPUT_DIR)

N_SECTIONS = 40                 # probe 2 is at node 40
N_OFFSET = 0                    # n = iteration + N_OFFSET (iteration 1 = n 1)

# Iterations with only one bound saved are kept, with delta f taken as the
# mean half-range of the three nearest complete points, and flagged.
INCLUDE_INCOMPLETE = True

# Reuse the per-file fits from the most recent run instead of refitting all
# the raw CSVs (much faster). Set to True after adding or changing raw files.
REFIT = False

# Manual corrections for files whose name doesn't match the phase point they
# recorded: {file name: (n, version)}. The measured in/out-of-phase state
# shows which n a file belongs to. For our data, 26-28_1 is really the upper
# bound of n = 27, so iterations 29-32 are n = 28-31.
RELABEL = {
    "26-28_1.CSV": (27, 2),
    "26-29_1.CSV": (28, 1), "26-29_2.CSV": (28, 2),
    "26-30_1.CSV": (29, 1), "26-30_2.CSV": (29, 2),
    "26-31_1.CSV": (30, 1), "26-31_2.CSV": (30, 2),
    "26-32_1.CSV": (31, 1),
}

# Two bounds closer than this (Hz) are treated as a duplicate save.
DUPLICATE_TOL_HZ = 5.0

# Circuit values (Fig. 2.3): generator output resistance and the series
# resistor between the input BNC and node 0. Used with C3 to get Z_in.
R_GEN_OHM = 50.0
R_IN_OHM = 100.0

# Nominal component values and tolerances
L_NOM, C_NOM = 330e-6, 15e-9
DLC_FRAC = 0.5 * np.hypot(0.20, 0.10)          # fractional error on 1/sqrt(LC)

# 26-<iteration>_<version>.csv, also accepting zero-padded numbers (e.g. _01)
FILE_RE = re.compile(r"(?<!\d)26-0*(\d+)_0*([12])\.csv$", re.IGNORECASE)


# ============================================================== output folder + log
RUN_DIR = os.path.join(OUTPUT_DIR, datetime.now().strftime("run_%Y-%m-%d_%H-%M-%S"))
os.makedirs(RUN_DIR, exist_ok=True)


class Tee:
    """Send everything printed to the screen and to the results file."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)

    def flush(self):
        for st in self.streams:
            st.flush()


_log = open(os.path.join(RUN_DIR, "task26_results.txt"), "w", encoding="utf-8")
sys.stdout = Tee(sys.__stdout__, _log)


def out(name):
    return os.path.join(RUN_DIR, name)


print("Task 2.6 analysis -", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
print(f"Data folder:   {DATA_DIR}")
print(f"Output folder: {RUN_DIR}\n")


# ============================================================== helpers
def wrap_pi(x):
    """Wrap an angle to (-pi, pi]."""
    return np.angle(np.exp(1j * np.asarray(x)))


def load_trace(path):
    """Return t, V_in (C1), V_out (C2), V_gen (C3 or None), number of columns."""
    df = pd.read_csv(path)
    cols = {c.strip().lower(): c for c in df.columns}
    t = df[df.columns[0]].to_numpy(float)
    v1 = df[cols["c1 in v"]].to_numpy(float)
    v2 = df[cols["c2 in v"]].to_numpy(float)
    v3 = df[cols["c3 in v"]].to_numpy(float) if "c3 in v" in cols else None
    return t, v1, v2, v3, df.shape[1]


def initial_frequency(t, v):
    """FFT peak with zero padding and parabolic interpolation."""
    dt = np.median(np.diff(t))
    v = v - v.mean()
    nfft = 16 * len(v)
    spec = np.abs(np.fft.rfft(v * np.hanning(len(v)), nfft))
    freqs = np.fft.rfftfreq(nfft, dt)
    k = np.argmax(spec[1:]) + 1
    if 1 <= k < len(spec) - 1:
        a, b, c = np.log(spec[k - 1:k + 2] + 1e-300)
        k = k + 0.5 * (a - c) / (a - 2 * b + c)
    return k * (freqs[1] - freqs[0])


def fit_file(t, v1, v2, v3=None):
    """
    Joint fit:  V_i(t) = a_i sin(wt) + b_i cos(wt) + c_i,  shared w = 2 pi f.
    The phasor of each channel is a_i + i b_i (amplitude A = |phasor|, and
    V = A sin(wt + phi) with phi = arg(phasor)).
    """
    t = t - t.mean()                       # reduces f-phase correlation
    f0 = initial_frequency(t, v1)
    w0 = 2 * np.pi * f0
    M = np.column_stack([np.sin(w0 * t), np.cos(w0 * t), np.ones_like(t)])
    p1 = np.linalg.lstsq(M, v1, rcond=None)[0]
    p2 = np.linalg.lstsq(M, v2, rcond=None)[0]
    x0 = np.concatenate([[f0], p1, p2])
    scale = np.array([f0, 1, 1, 1, 1, 1, 1])

    def resid(x):
        f, a1, b1, c1, a2, b2, c2 = x * scale
        s, c = np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t)
        return np.concatenate([a1 * s + b1 * c + c1 - v1,
                               a2 * s + b2 * c + c2 - v2])

    sol = least_squares(resid, x0 / scale, method="lm")
    x = sol.x * scale
    J = sol.jac / scale
    dof = len(sol.fun) - len(x)
    s2 = np.sum(sol.fun ** 2) / dof
    cov = np.linalg.pinv(J.T @ J) * s2

    f, a1, b1, c1, a2, b2, c2 = x
    A1, A2 = np.hypot(a1, b1), np.hypot(a2, b2)
    ph1, ph2 = np.arctan2(b1, a1), np.arctan2(b2, a2)

    # uncertainties of derived quantities [A1, A2, dphi, ratio]
    G = np.zeros((4, 7))
    G[0, 1:3] = [a1 / A1, b1 / A1]
    G[1, 4:6] = [a2 / A2, b2 / A2]
    G[2, 1:3] = np.array([-b1, a1]) / A1 ** 2
    G[2, 4:6] = -np.array([-b2, a2]) / A2 ** 2
    r = A2 / A1
    G[3, 1:3] = -r / A1 * np.array([a1 / A1, b1 / A1])
    G[3, 4:6] = (1 / A1) * np.array([a2 / A2, b2 / A2])
    dA1, dA2, ddphi, dratio = np.sqrt(np.diag(G @ cov @ G.T))

    res = dict(f=f, df_fit=np.sqrt(cov[0, 0]),
               A_in=A1, dA_in=dA1, A_out=A2, dA_out=dA2,
               ratio=r, dratio=dratio,
               dphi=(ph1 - ph2) % (2 * np.pi), ddphi=ddphi,
               rms_resid=np.sqrt(s2),
               A_gen=np.nan, Zin_ohm=np.nan, Zin_deg=np.nan,
               V_open=np.nan, ratio_out_gen=np.nan)

    if v3 is not None:
        # generator channel: linear fit at the already-fitted frequency
        w = 2 * np.pi * f
        M = np.column_stack([np.sin(w * t), np.cos(w * t), np.ones_like(t)])
        a3, b3, _ = np.linalg.lstsq(M, v3, rcond=None)[0]
        P1, P2, P3 = complex(a1, b1), complex(a2, b2), complex(a3, b3)
        I_in = (P3 - P1) / R_IN_OHM                     # current into the line
        Zin = P1 / I_in                                 # impedance at node 0
        res.update(A_gen=abs(P3),
                   Zin_ohm=abs(Zin), Zin_deg=np.degrees(np.angle(Zin)),
                   V_open=abs(P3 + R_GEN_OHM * I_in),   # generator EMF amplitude
                   ratio_out_gen=abs(P2) / abs(P3))
    return res


# ============================================================== 1. per-file fits
files = []
for p in glob.glob(os.path.join(DATA_DIR, "*")):
    m = FILE_RE.search(os.path.basename(p))
    if m:
        files.append((int(m.group(1)), int(m.group(2)), p))
files.sort()

# most recent earlier fits file, if any
previous = sorted(glob.glob(os.path.join(OUTPUT_DIR, "run_*", "task26_file_fits.csv")))
previous = [p for p in previous if os.path.dirname(p) != RUN_DIR]
fits = None
if not REFIT and previous:
    cached = pd.read_csv(previous[-1])
    if "A_gen" in cached.columns:
        fits = cached
        print(f"Reusing per-file fits from {previous[-1]}")
        print("(set REFIT = True to refit the raw CSVs)\n")
    else:
        print("Earlier fits file is from an older version of the script - refitting.\n")

if fits is None:
    if not files:
        sys.exit(f"No files matching 26-<iteration>_<version>.csv found in {DATA_DIR!r}")
    rows = []
    for it, ver, path in files:
        t, v1, v2, v3, ncol = load_trace(path)
        res = fit_file(t, v1, v2, v3)
        rows.append(dict(file=os.path.basename(path), iteration=it, version=ver,
                         n_columns=ncol, **res))
        print(f"{os.path.basename(path):>14s}: f = {res['f']:10.1f} Hz, "
              f"Vout/Vin = {res['ratio']:.4f}, phase lag = {res['dphi']:.4f} rad")
    fits = pd.DataFrame(rows)
    print()

# assign each file to its phase point n
fits["n"] = fits["iteration"] + N_OFFSET
fits["relabelled"] = False
for i, name in fits["file"].items():
    key = next((k for k in RELABEL if k.lower() == name.lower()), None)
    if key:
        fits.at[i, "n"], fits.at[i, "version"] = RELABEL[key]
        fits.at[i, "relabelled"] = True
        print(f"Relabelled {name} -> n = {RELABEL[key][0]}, version {RELABEL[key][1]}")
fits["bound"] = np.where(fits["version"] == 1, "lower", "upper")
fits.to_csv(out("task26_file_fits.csv"), index=False)

# files whose measured phase state disagrees with their n
state = np.where(np.abs(wrap_pi(fits["dphi"])) < np.pi / 2, 0, 1)   # 0 in, 1 out
for _, r in fits[state != fits["n"] % 2].iterrows():
    print(f"!! {r.file}: measured {'in' if r.n % 2 else 'out of'} phase, "
          f"but n = {r.n} should be {'out of' if r.n % 2 else 'in'} phase")

# ============================================================== 2. phase points
AMP_COLS = ["A_in", "A_out", "ratio", "A_gen", "ratio_out_gen", "Zin_ohm", "Zin_deg"]
points = []
half_ranges = {}
for n, grp in fits.groupby("n"):
    target = n * np.pi
    off = np.abs(wrap_pi(grp["dphi"].to_numpy() - target))
    parity_ok = bool(np.all(off < np.pi / 2))

    lo, hi = grp[grp.version == 1], grp[grp.version == 2]
    complete = len(lo) == 1 and len(hi) == 1
    if complete and abs(hi.f.iloc[0] - lo.f.iloc[0]) < DUPLICATE_TOL_HZ:
        print(f"!! n = {n}: both bounds at the same frequency "
              f"({lo.f.iloc[0]:.1f} Hz) - treated as one bound")
        complete = False
        grp = lo

    rec = dict(n=n, phase="in" if n % 2 == 0 else "out",
               complete=complete, parity_ok=parity_ok,
               k_n=n * np.pi / N_SECTIONS,
               lambda_n=2 * N_SECTIONS / n if n else np.inf,
               f_n_interp=np.nan, bracketed=np.nan)

    if complete:
        f_lo, f_hi = lo.f.iloc[0], hi.f.iloc[0]
        rec.update(f_lower=f_lo, f_upper=f_hi,
                   f_n=0.5 * (f_lo + f_hi), df_n=0.5 * abs(f_hi - f_lo))
        half_ranges[n] = rec["df_n"]
        p_lo = target + wrap_pi(lo.dphi.iloc[0] - target)
        p_hi = target + wrap_pi(hi.dphi.iloc[0] - target)
        if p_hi != p_lo and parity_ok:
            rec["f_n_interp"] = f_lo + (target - p_lo) * (f_hi - f_lo) / (p_hi - p_lo)
            rec["bracketed"] = bool(min(p_lo, p_hi) <= target <= max(p_lo, p_hi))
    else:
        only = grp.iloc[0]
        rec.update(f_lower=only.f if only.version == 1 else np.nan,
                   f_upper=only.f if only.version == 2 else np.nan,
                   f_n=only.f, df_n=np.nan)

    # amplitudes: mean over the bounds; uncertainty = larger of half the
    # spread between bounds and the fit error
    for q in AMP_COLS:
        vals = grp[q].to_numpy(float)
        rec[q] = np.nanmean(vals) if np.any(np.isfinite(vals)) else np.nan
        spread = 0.5 * np.ptp(vals) if len(vals) > 1 else 0.0
        err = np.sqrt(np.sum(grp["d" + q].to_numpy() ** 2)) / len(vals) \
            if "d" + q in grp else 0.0
        rec["d" + q] = max(spread, err)
    points.append(rec)

pts = pd.DataFrame(points).sort_values("n").reset_index(drop=True)
for i in pts.index[~pts.complete]:
    near = sorted(half_ranges, key=lambda j: abs(j - pts.at[i, "n"]))[:3]
    pts.at[i, "df_n"] = np.mean([half_ranges[j] for j in near]) if near else np.nan
if not INCLUDE_INCOMPLETE:
    pts = pts[pts.complete].reset_index(drop=True)

cols = ["n", "phase", "f_lower", "f_upper", "f_n", "df_n", "f_n_interp", "bracketed",
        "A_in", "dA_in", "A_out", "dA_out", "ratio", "dratio",
        "A_gen", "dA_gen", "ratio_out_gen", "dratio_out_gen", "Zin_ohm", "Zin_deg",
        "k_n", "lambda_n", "complete", "parity_ok"]
pts = pts[cols]
pts.to_csv(out("task26_phase_points.csv"), index=False)

print("\nPHASE POINTS")
print(" n  phase  f_n (kHz)           f_interp   V_in    V_out   Vout/Vin   "
      "V_gen   |Z_in| (ohm)")
for _, r in pts.iterrows():
    fi = f"{r.f_n_interp/1e3:8.3f}" if pd.notna(r.f_n_interp) else "     ---"
    g = f"{r.A_gen:6.3f}" if pd.notna(r.A_gen) else "   ---"
    z = f"{r.Zin_ohm:5.0f} @ {r.Zin_deg:4.0f} deg" if pd.notna(r.Zin_ohm) else "   ---"
    flag = "" if r.complete else "  [one bound only]"
    if not r.parity_ok:
        flag += "  [!! phase state mismatch]"
    print(f"{r.n:2d}  {r.phase:>4s}  {r.f_n/1e3:8.3f} ± {r.df_n/1e3:5.3f}  {fi}  "
          f"{r.A_in:6.3f}  {r.A_out:6.3f}  {r.ratio:6.3f}     {g}   {z}{flag}")

# ============================================================== 3. dispersion fit
sq_nom = np.sqrt(L_NOM * C_NOM)
fc_nom = 1 / (np.pi * sq_nom)
dfc_nom = fc_nom * DLC_FRAC


def lumped(n, fc):
    return fc * np.sin(n * np.pi / (2 * N_SECTIONS))


good = pts[pts.parity_ok & np.isfinite(pts.df_n)]
popt, pcov = curve_fit(lumped, good.n, good.f_n, p0=[fc_nom],
                       sigma=good.df_n, absolute_sigma=True)
fc_fit = popt[0]
chi2 = np.sum(((good.f_n - lumped(good.n, fc_fit)) / good.df_n) ** 2)
dof = len(good) - 1
chi2_red = chi2 / dof
# if the scatter is bigger than the error bars suggest, inflate the error
dfc_fit = np.sqrt(pcov[0, 0]) * max(1.0, np.sqrt(chi2_red))
sq_fit = 1 / (np.pi * fc_fit)
v0_fit = np.pi * fc_fit
dv0_fit = np.pi * dfc_fit
t_stat = abs(fc_fit - fc_nom) / np.hypot(dfc_fit, dfc_nom)

print("\nLUMPED-LINE DISPERSION FIT   f_n = f_c sin(n pi / 80)")
print(f"  points used        = {len(good)}")
print(f"  f_c                = {fc_fit/1e3:.3f} ± {dfc_fit/1e3:.3f} kHz")
print(f"  reduced chi^2      = {chi2_red:.2f}  (dof = {dof})")
print(f"  sqrt(LC)           = {sq_fit*1e6:.4f} µs")
print(f"  v0 = 1/sqrt(LC)    = ({v0_fit/1e5:.3f} ± {dv0_fit/1e5:.3f}) x 10^5 sections/s")
print(f"  nominal f_c        = {fc_nom/1e3:.1f} ± {dfc_nom/1e3:.1f} kHz "
      f"(L = 330 µH ± 20 %, C = 15 nF ± 10 %)")
print(f"  compatibility      = {t_stat:.2f} sigma -> "
      + ("compatible" if t_stat < 2 else "NOT compatible at 2 sigma"))

if pts.A_gen.notna().any():
    print("\nGENERATOR AND INPUT IMPEDANCE (from C3)")
    vo = fits.V_open.dropna()
    print(f"  generator open-circuit amplitude = {vo.mean():.3f} V "
          f"(range {vo.min():.3f} - {vo.max():.3f} V over {len(vo)} files)")
    zz = pts.Zin_ohm.dropna()
    print(f"  |Z_in| at node 0 ranges {zz.min():.0f} - {zz.max():.0f} ohm "
          f"over the phase points")

# ============================================================== 4a. Lissajous gallery
def lissajous_gallery():
    avail = list(pts.n)
    want = [1, 2, 3, 4, 8, 16, 24, 31]
    pick = ([n for n in want if n in avail] or avail[:8])[:8]
    rows = [fits[fits.n == n].sort_values("version").iloc[0] for n in pick]
    paths = [os.path.join(DATA_DIR, r.file) for r in rows]
    if not all(os.path.exists(p) for p in paths):
        print(f"\nLissajous gallery skipped: raw CSVs not found in {DATA_DIR!r}")
        return
    ncols = 4
    nrows = int(np.ceil(len(pick) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.6 * nrows),
                             squeeze=False)
    lim = 1.15 * max(fits.A_in.max(), fits.A_out.max())
    for ax, n, row, path in zip(axes.flat, pick, rows, paths):
        t, v1, v2, _, _ = load_trace(path)
        step = max(1, len(t) // 6000)
        color = "#2c6fbb" if n % 2 == 0 else "#c0392b"
        ax.plot(v1[::step], v2[::step], ".", ms=1, color=color, alpha=0.5)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.axhline(0, color="0.8", lw=0.6)
        ax.axvline(0, color="0.8", lw=0.6)
        ax.set_title(f"n = {n} ({'in' if n % 2 == 0 else 'out of'} phase)\n"
                     f"f = {row.f/1e3:.2f} kHz", fontsize=10)
        ax.tick_params(labelsize=8)
    for ax in axes.flat[len(pick):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel(r"$V_{\mathrm{in}}$ (V)", fontsize=10)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$V_{\mathrm{out}}$ (V)", fontsize=10)
    fig.suptitle("Lissajous figures at the phase points (same scale on every panel)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(out("task26_lissajous_gallery.png"), dpi=160)
    plt.close(fig)


lissajous_gallery()

# ============================================================== 4b. f_n vs n
fig, ax = plt.subplots(figsize=(7, 5))
nn = np.linspace(0, N_SECTIONS, 400)
ax.fill_between(nn, lumped(nn, fc_nom - dfc_nom) / 1e3, lumped(nn, fc_nom + dfc_nom) / 1e3,
                color="0.6", alpha=0.18, lw=0, label="Nominal components ±1σ")
ax.plot(nn, lumped(nn, fc_nom) / 1e3, "-", color="0.4", lw=1.3,
        label=rf"Lumped line, nominal: $f_c$ = {fc_nom/1e3:.0f} kHz")
ax.plot(nn, nn / (2 * N_SECTIONS * sq_nom) / 1e3, ":", color="0.4", lw=1.3,
        label=r"Continuum, nominal: $n/(80\sqrt{LC})$")
ax.plot(nn, lumped(nn, fc_fit) / 1e3, "-", color="#c0392b", lw=1.3, alpha=0.8,
        label=rf"Fit: $f_c$ = {fc_fit/1e3:.1f} ± {dfc_fit/1e3:.1f} kHz")
comp, inc = pts[pts.complete], pts[~pts.complete]
ax.errorbar(comp.n, comp.f_n / 1e3, yerr=comp.df_n / 1e3, fmt="o", color="#c0392b",
            ms=5, capsize=3, label="Measured (midpoint ± half-range)")
if len(inc):
    ax.errorbar(inc.n, inc.f_n / 1e3, yerr=inc.df_n / 1e3, fmt="s", color="#c0392b",
                mfc="white", ms=5, capsize=3, label="Measured, one bound only")
ax.set_xlabel("Phase-point number $n$", fontsize=12)
ax.set_ylabel("Frequency $f_n$ (kHz)", fontsize=12)
ax.set_title("Frequencies of the in/out-of-phase points", fontsize=13)
ax.grid(alpha=0.3)
ax.set_xlim(0, N_SECTIONS)
ax.set_ylim(0, None)
ax.legend(fontsize=9, loc="upper left")
fig.tight_layout()
fig.savefig(out("task26_frequency_vs_n.png"), dpi=160)
plt.close(fig)

# ============================================================== 4c. amplitudes
fig, ax = plt.subplots(figsize=(7, 4.5))
if pts.A_gen.notna().any():
    g = pts[pts.A_gen.notna()]
    ax.plot(g.f_n / 1e3, g.A_gen, "^-", color="0.5", ms=4, lw=1,
            label=r"$V_{\mathrm{gen}}$ (C3, input BNC)")
ax.plot(pts.f_n / 1e3, pts.A_in, "o-", color="#2c6fbb", ms=4, lw=1,
        label=r"$V_{\mathrm{in}}$ (C1, node 0)")
ax.plot(pts.f_n / 1e3, pts.A_out, "s-", color="#c0392b", ms=4, lw=1,
        label=r"$V_{\mathrm{out}}$ (C2, node 40)")
ax.set_xlabel("Frequency (kHz)", fontsize=12)
ax.set_ylabel("Fitted amplitude (V)", fontsize=12)
ax.set_title("Amplitudes at the phase points", fontsize=13)
ax.grid(alpha=0.3)
ax.set_ylim(0, None)
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(out("task26_amplitudes.png"), dpi=160)
plt.close(fig)

print(f"\nSaved to {RUN_DIR}:")
for name in sorted(os.listdir(RUN_DIR)):
    print("  " + name)

sys.stdout = sys.__stdout__
_log.close()