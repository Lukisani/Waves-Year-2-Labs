"""
Task 2.6 - Phase points of the lumped transmission line (Lissajous method).

For every frequency at which the Lissajous figure became a straight line you
saved two CSVs: the lower (version 1) and upper (version 2) ends of the
frequency range over which the line looked straight. File names:

    26-<iteration>_<version>.CSV      e.g. 26-1_2.CSV = iteration 1, upper bound

What this script does
---------------------
1. Fits every CSV (works with 3- or 4-column files; only C1 and C2 are used):
   a joint sine fit to C1 (node 0, V_in) and C2 (node 40, V_out) with a shared
   frequency. This gives f, both amplitudes, and the phase lag of V_out
   behind V_in, each with a fit uncertainty.
   -> saved to  task26_file_fits.csv   (one row per file: the intermediate
      data file, reused for Task 2.7)

2. Combines the two versions of each iteration into one phase point:
     n              = iteration number (iteration 1 = first out-of-phase point)
     in/out phase   = even/odd n, checked against the measured phase lag
     f_n            = midpoint of [f_lower, f_upper],  delta f = half the range
     f_n (interp)   = frequency where the fitted phase lag is exactly n*pi,
                      interpolated between the two versions (a cross-check
                      that uses the phase information in the traces)
     V_in, V_out, V_out/V_in averaged over the two versions
     k_n = n*pi/40 rad/section,  lambda_n = 80/n sections
   -> saved to  task26_phase_points.csv

3. Figures:
     task26_lissajous_gallery.png  - Lissajous figures for a selection of n
     task26_frequency_vs_n.png     - f_n vs n, compared with the lumped-line
                                     and continuum predictions

Usage
-----
Put all the 26-*.CSV files in one folder and run:
    python task2_6_analysis.py <folder>
(default folder: the current directory)
"""
import re
import sys
import glob
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

# ============================================================== settings
BASE = os.path.dirname(os.path.abspath(__file__))   # the folder this script is in

DATA_DIR = os.path.join(BASE, "Task 2.6", "Task 2.6 data_input")
OUTPUT_DIR = os.path.join(BASE, "Task 2.6", "Task 2.6 data_output")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.chdir(OUTPUT_DIR)


N_SECTIONS = 40                 # probe 2 is at node 40
N_OFFSET = 0                    # n = iteration + N_OFFSET (iteration 1 = n 1)

# Iterations with only one version saved (e.g. iteration 32).
# If True they are kept, with delta f taken as the mean half-range of the
# three nearest complete iterations, and flagged as 'incomplete'.
INCLUDE_INCOMPLETE = True

# Nominal component values for the comparison curve in the f_n vs n plot
L_NOM, C_NOM = 330e-6, 15e-9
DLC_FRAC = 0.5 * np.hypot(0.20, 0.10)          # fractional error on 1/sqrt(LC)

FILE_RE = re.compile(r"(?<!\d)26-(\d+)_([12])\.csv$", re.IGNORECASE)


# ============================================================== helpers
def wrap_pi(x):
    """Wrap an angle to (-pi, pi]."""
    return np.angle(np.exp(1j * x))


def load_trace(path):
    """Return t, V_in (C1), V_out (C2). Works whether or not C3 was saved."""
    df = pd.read_csv(path)
    cols = {c.strip().lower(): c for c in df.columns}
    t = df[df.columns[0]].to_numpy(float)
    v1 = df[cols["c1 in v"]].to_numpy(float)
    v2 = df[cols["c2 in v"]].to_numpy(float)
    return t, v1, v2, df.shape[1]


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


def fit_pair(t, v1, v2):
    """
    Joint fit:  V_i(t) = a_i sin(wt) + b_i cos(wt) + c_i,  shared w = 2 pi f.
    The (a, b) form avoids sign/phase ambiguity; amplitude and phase follow from
    A = hypot(a, b), phi = atan2(b, a), i.e. V = A sin(wt + phi) + c.
    Returns dict with values and 1-sigma fit uncertainties.
    """
    t = t - t.mean()                       # reduces f-phase correlation
    f0 = initial_frequency(t, v1)
    w0 = 2 * np.pi * f0
    # linear least squares for the amplitudes at the initial frequency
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
    J = sol.jac / scale                     # Jacobian w.r.t. unscaled params
    dof = len(sol.fun) - len(x)
    s2 = np.sum(sol.fun ** 2) / dof
    cov = np.linalg.pinv(J.T @ J) * s2

    f, a1, b1, c1, a2, b2, c2 = x
    A1, A2 = np.hypot(a1, b1), np.hypot(a2, b2)
    ph1, ph2 = np.arctan2(b1, a1), np.arctan2(b2, a2)

    # Jacobian of derived quantities [A1, A2, dphi, ratio] w.r.t. x
    G = np.zeros((4, 7))
    G[0, 1:3] = [a1 / A1, b1 / A1]
    G[1, 4:6] = [a2 / A2, b2 / A2]
    dph1 = np.array([-b1, a1]) / A1 ** 2
    dph2 = np.array([-b2, a2]) / A2 ** 2
    G[2, 1:3] = dph1                        # dphi = ph1 - ph2 (output lag)
    G[2, 4:6] = -dph2
    r = A2 / A1
    G[3, 1:3] = -r / A1 * np.array([a1 / A1, b1 / A1])
    G[3, 4:6] = (1 / A1) * np.array([a2 / A2, b2 / A2])
    dcov = G @ cov @ G.T
    dA1, dA2, ddphi, dratio = np.sqrt(np.diag(dcov))

    return dict(f=f, df_fit=np.sqrt(cov[0, 0]),
                A_in=A1, dA_in=dA1, A_out=A2, dA_out=dA2,
                ratio=r, dratio=dratio,
                dphi=(ph1 - ph2) % (2 * np.pi), ddphi=ddphi,
                rms_resid=np.sqrt(s2))


# ============================================================== 1. per-file fits
files = []
for p in glob.glob(os.path.join(DATA_DIR, "*")):
    m = FILE_RE.search(os.path.basename(p))
    if m:
        files.append((int(m.group(1)), int(m.group(2)), p))
files.sort()
if not files:
    sys.exit(f"No files matching 26-<iteration>_<version>.csv found in {DATA_DIR!r}")

rows = []
for it, ver, path in files:
    t, v1, v2, ncol = load_trace(path)
    res = fit_pair(t, v1, v2)
    rows.append(dict(file=os.path.basename(path), iteration=it, version=ver,
                     bound="lower" if ver == 1 else "upper",
                     n_columns=ncol, **res))
    print(f"{os.path.basename(path):>22s}: f = {res['f']:10.1f} Hz, "
          f"Vout/Vin = {res['ratio']:.4f}, phase lag = {res['dphi']:.4f} rad")

fits = pd.DataFrame(rows)
fits.to_csv("task26_file_fits.csv", index=False)
print("\nSaved per-file fits to task26_file_fits.csv")

# ============================================================== 2. phase points
points = []
half_ranges = {}
for it, grp in fits.groupby("iteration"):
    n = it + N_OFFSET
    target = n * np.pi
    # unwrap each file's phase lag to the branch nearest n*pi
    phi_total = target + wrap_pi(grp["dphi"].to_numpy() - target)
    off = np.abs(wrap_pi(grp["dphi"].to_numpy() - target))
    parity_ok = bool(np.all(off < np.pi / 2))

    lo = grp[grp.version == 1]
    hi = grp[grp.version == 2]
    complete = len(lo) == 1 and len(hi) == 1

    rec = dict(n=n, iteration=it,
               phase="in" if n % 2 == 0 else "out",
               complete=complete, parity_ok=parity_ok,
               k_n=n * np.pi / N_SECTIONS,
               lambda_n=2 * N_SECTIONS / n if n else np.inf)

    if complete:
        f_lo, f_hi = lo.f.iloc[0], hi.f.iloc[0]
        rec.update(f_lower=f_lo, f_upper=f_hi,
                   f_n=0.5 * (f_lo + f_hi), df_n=0.5 * abs(f_hi - f_lo))
        half_ranges[it] = rec["df_n"]
        # interpolate the frequency at which the phase lag equals n*pi exactly
        p_lo = target + wrap_pi(lo.dphi.iloc[0] - target)
        p_hi = target + wrap_pi(hi.dphi.iloc[0] - target)
        if p_hi != p_lo and parity_ok:
            rec["f_n_interp"] = f_lo + (target - p_lo) * (f_hi - f_lo) / (p_hi - p_lo)
            rec["bracketed"] = bool(min(p_lo, p_hi) <= target <= max(p_lo, p_hi))
        rec["phi_lower"], rec["phi_upper"] = p_lo, p_hi
    else:
        only = grp.iloc[0]
        rec.update(f_lower=only.f if only.version == 1 else np.nan,
                   f_upper=only.f if only.version == 2 else np.nan,
                   f_n=only.f, df_n=np.nan)

    # amplitudes: mean of available versions; uncertainty = larger of
    # half the spread between versions and the fit error
    for q in ("A_in", "A_out", "ratio"):
        vals = grp[q].to_numpy()
        errs = grp["d" + q].to_numpy()
        spread = 0.5 * np.ptp(vals) if len(vals) > 1 else 0.0
        rec[q] = vals.mean()
        rec["d" + q] = max(spread, np.sqrt(np.sum(errs ** 2)) / len(vals))
    points.append(rec)

pts = pd.DataFrame(points).sort_values("n").reset_index(drop=True)

# incomplete iterations: borrow delta f from the nearest complete ones
for i in pts.index[~pts.complete]:
    it = pts.at[i, "iteration"]
    near = sorted(half_ranges, key=lambda j: abs(j - it))[:3]
    pts.at[i, "df_n"] = np.mean([half_ranges[j] for j in near]) if near else np.nan
if not INCLUDE_INCOMPLETE:
    pts = pts[pts.complete].reset_index(drop=True)

cols = ["n", "phase", "f_lower", "f_upper", "f_n", "df_n", "f_n_interp",
        "bracketed", "A_in", "dA_in", "A_out", "dA_out", "ratio", "dratio",
        "k_n", "lambda_n", "complete", "parity_ok", "phi_lower", "phi_upper"]
pts = pts[[c for c in cols if c in pts.columns]]
pts.to_csv("task26_phase_points.csv", index=False)

print("\n n  phase   f_n (kHz)          f_interp (kHz)  Vin (V)  Vout (V)  Vout/Vin")
for _, r in pts.iterrows():
    fi = f"{r.f_n_interp/1e3:9.3f}" if "f_n_interp" in r and pd.notna(r.f_n_interp) else "      ---"
    flag = "" if r.complete else "  (incomplete: one bound only)"
    if not r.parity_ok:
        flag += "  !! phase lag does not match in/out-of-phase expectation"
    print(f"{r.n:2d}  {r.phase:>4s}   {r.f_n/1e3:8.3f} ± {r.df_n/1e3:6.3f}   {fi}"
          f"      {r.A_in:6.3f}   {r.A_out:6.3f}   {r.ratio:.3f} ± {r.dratio:.3f}{flag}")
print("\nSaved phase points to task26_phase_points.csv")

# ============================================================== 3a. Lissajous gallery
avail = list(pts.n)
want = [1, 2, 3, 4, 8, 16, 24, 32]
pick = [n for n in want if n in avail] or avail[:8]
pick = pick[:8]

ncols = 4
nrows = int(np.ceil(len(pick) / ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.6 * nrows),
                         squeeze=False)
lim = 1.15 * fits.A_in.max()
for ax, n in zip(axes.flat, pick):
    row = fits[(fits.iteration == n - N_OFFSET)].sort_values("version").iloc[0]
    t, v1, v2, _ = load_trace(os.path.join(DATA_DIR, row.file))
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
fig.savefig("task26_lissajous_gallery.png", dpi=160)
plt.close(fig)

# ============================================================== 3b. f_n vs n
fig, ax = plt.subplots(figsize=(7, 5))
nn = np.linspace(0, N_SECTIONS, 400)
sq = np.sqrt(L_NOM * C_NOM)
fc = 1 / (np.pi * sq)
f_lumped = fc * np.sin(nn * np.pi / (2 * N_SECTIONS))
f_cont = nn / (2 * N_SECTIONS * sq)
ax.fill_between(nn, f_lumped * (1 - DLC_FRAC) / 1e3, f_lumped * (1 + DLC_FRAC) / 1e3,
                color="0.6", alpha=0.18, lw=0, label="Lumped-line theory ±1σ (tolerances)")
ax.plot(nn, f_lumped / 1e3, "-", color="0.35", lw=1.4,
        label=r"Lumped line: $f_c \sin(n\pi/80)$, nominal $L, C$")
ax.plot(nn, f_cont / 1e3, ":", color="0.35", lw=1.4,
        label=r"Continuum: $n / (80\sqrt{LC})$")
comp = pts[pts.complete]
inc = pts[~pts.complete]
for sub, mk, lab in ((comp, "o", "Measured (midpoint ± half-range)"),
                     (inc, "s", "Measured, one bound only")):
    if len(sub):
        ax.errorbar(sub.n, sub.f_n / 1e3, yerr=sub.df_n / 1e3, fmt=mk,
                    color="#c0392b", ms=5, capsize=3, label=lab,
                    mfc="#c0392b" if mk == "o" else "white")
ax.set_xlabel("Phase-point number $n$", fontsize=12)
ax.set_ylabel("Frequency $f_n$ (kHz)", fontsize=12)
ax.set_title("Frequencies of the in/out-of-phase points", fontsize=13)
ax.grid(alpha=0.3)
ax.set_xlim(0, N_SECTIONS)
ax.set_ylim(0, None)
ax.legend(fontsize=9, loc="upper left")
fig.tight_layout()
fig.savefig("task26_frequency_vs_n.png", dpi=160)
plt.close(fig)
print("Saved task26_lissajous_gallery.png and task26_frequency_vs_n.png")