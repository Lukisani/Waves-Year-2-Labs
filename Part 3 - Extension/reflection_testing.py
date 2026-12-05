"""
Where do the swings of Z_in at the phase points come from, and how much component
disorder do they imply?

Transfer-matrix model of the board (Fig. 2.3): 40 sections, C/2 at each end
(C0a/C0b and C40a/C40b in series), series loss R(f) per inductor (MEASURED in
ext2_loss_analysis.py), termination R_T.

Datasets
  A  Task 2.6 phase points (task26_phase_points.csv)          - R_T not measured -> fitted
  B  Session-3 matched control (matched_termination_control_data/, 20 phase points)
                                                              - R_T = 142.8 ohm measured

Steps
  1  Reference model: a UNIFORM line with the measured loss.
     Z0 = sqrt(L/C) is fitted ONCE, from the low-frequency points (f < F_FIT_MAX) of the
     three session-3 terminations together (R_T measured for each; R_T and Z0 would be
     degenerate with a single termination).
     Dataset B: R_T measured. Dataset A: R_T fitted to its low-frequency points, where
     the line is nearly transparent so Z_in follows R_T closely. (The high-frequency
     swings do not depend on R_T - shown by the termination test - so fitting R_T
     cannot absorb them.)
  2  Swing measure S = rms over the phase points of ln(|Z_meas| / |Z_ref|): the rms log
     deviation from the uniform lossy line, i.e. the part NOT explained by loss and R_T.
     Error bar: bootstrap over the points (+ effect of the R_T / Z0 uncertainty).
  3  Monte Carlo: lines with random components (L uniform within +-20 t %, C within
     +-10 t %, t = fraction of the rated tolerance), same loss and R_T, evaluated at
     their own phase points. S for each simulated line -> distribution of S vs t.
     The disorder levels consistent with the measured S answer the research question.

Outputs (new folder each run): reflection_output/run_<date>_<time>/
  reflection_results.txt, reflections.png
"""
import os
import sys
import glob
import re
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

# ============================================================== settings
BASE = os.path.dirname(os.path.abspath(__file__))
TASK26 = os.path.join(BASE, "task26_phase_points.csv")
MATCHED_DIR = os.path.join(BASE, "matched_termination_control_data")
TERM_DIRS = {                      # used to fix Z0: folder -> measured R_T (ohm)
    "matched_termination_control_data": 142.8,
    "Termination=75_data": 70.6,
    "Termination=300_data": 299.8,
}
LEAD = 0.03
OUTPUT_DIR = os.path.join(BASE, "reflection_output")

N = 40
SQ = 2.1141e-6                     # sqrt(LC) from the dispersion fit (Tasks 2.6-2.7)
R_IN = 99.6                        # measured input resistor
RT_MATCHED = 142.8 - 0.03          # measured matched termination (minus lead resistance)
R_DC = (20.0 - 0.03) / N           # measured DC loss per inductor
# measured frequency-dependent loss (best fit in ext2_loss_analysis.py: skin + eddy)
LOSS_A, LOSS_B = 0.928, 1.82       # R = R_DC + A sqrt(f/100k) + B (f/100k)^2
F_FIT_MAX = 60e3                   # phase points below this fix R_T / Z0 of the reference
T_LEVELS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0]   # disorder (fraction of tolerance)
N_MC = 150                         # simulated lines per disorder level
N_BOOT = 5000
F_GRID = np.linspace(1e3, 147e3, 5000)
rng = np.random.default_rng(1)

loss = lambda f: R_DC + LOSS_A * np.sqrt(f / 1e5) + LOSS_B * (f / 1e5) ** 2

# ============================================================== output + log
RUN_DIR = os.path.join(OUTPUT_DIR, datetime.now().strftime("run_%Y-%m-%d_%H-%M-%S"))
os.makedirs(RUN_DIR, exist_ok=True)


class Tee:
    def __init__(self, *s):
        self.s = s

    def write(self, x):
        for st in self.s:
            st.write(x)

    def flush(self):
        for st in self.s:
            st.flush()


_log = open(os.path.join(RUN_DIR, "reflection_results.txt"), "w", encoding="utf-8")
sys.stdout = Tee(sys.__stdout__, _log)
print("Z_in swings and component disorder -", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
print(f"Loss per inductor: R = {R_DC:.3f} + {LOSS_A} sqrt(f/100k) + {LOSS_B} (f/100k)^2 ohm")


# ============================================================== model
def response(f, L, Cn, Rser, RT):
    """Z_in at node 0 and H = V40/V0 (ABCD matrices)."""
    w = 2 * np.pi * np.atleast_1d(f)
    A = np.ones_like(w, dtype=complex)
    B = np.zeros_like(A)
    C = np.zeros_like(A)
    D = np.ones_like(A)
    R = Rser(np.atleast_1d(f))

    def mul(A, B, C, D, a, b, c, d):
        return A * a + B * c, A * b + B * d, C * a + D * c, C * b + D * d
    for i in range(N):
        A, B, C, D = mul(A, B, C, D, 1, 0, 1j * w * Cn[i], 1)
        A, B, C, D = mul(A, B, C, D, 1, R + 1j * w * L[i], 0, 1)
    A, B, C, D = mul(A, B, C, D, 1, 0, 1j * w * Cn[N], 1)
    return (A * RT + B) / (C * RT + D), RT / (A * RT + B)


def uniform_line(z0):
    Cn = np.full(N + 1, SQ / z0)
    Cn[0] = Cn[N] = SQ / z0 / 2
    return np.full(N, SQ * z0), Cn


def disordered_line(z0, t):
    """Components drawn uniformly within t x the rated tolerance (L +-20 %, C +-10 %)."""
    L = SQ * z0 * (1 + rng.uniform(-0.20 * t, 0.20 * t, N))
    Cfull = SQ / z0 * (1 + rng.uniform(-0.10 * t, 0.10 * t, N + 3))
    Cn = np.empty(N + 1)
    Cn[0] = 1 / (1 / Cfull[0] + 1 / Cfull[1])          # two capacitors in series at each end
    Cn[1:N] = Cfull[2:N + 1]
    Cn[N] = 1 / (1 / Cfull[N + 1] + 1 / Cfull[N + 2])
    return L, Cn


def phase_points(L, Cn, RT, ns):
    """Frequencies where the phase lag of V40 behind V0 equals n pi, and Z_in there."""
    _, H = response(F_GRID, L, Cn, loss, RT)
    lag = -np.unwrap(np.angle(H))
    fn = {}
    for n in ns:
        idx = np.where((lag[:-1] - n * np.pi) * (lag[1:] - n * np.pi) <= 0)[0]
        if len(idx):
            i = idx[0]
            fn[n] = F_GRID[i] + (n * np.pi - lag[i]) / (lag[i + 1] - lag[i]) * (F_GRID[i + 1] - F_GRID[i])
    nn = np.array(sorted(fn))
    if len(nn) == 0:
        return nn, np.array([]), np.array([])
    f = np.array([fn[n] for n in nn])
    Z, _ = response(f, L, Cn, loss, RT)
    return nn, f, Z


# ============================================================== data
def fit_phasors(path):
    d = pd.read_csv(path)
    t = d.iloc[:, 0].to_numpy(float)
    t = t - t.mean()
    cols = [d.iloc[:, i].to_numpy(float) for i in (1, 2, 3)]
    v = cols[0] - cols[0].mean()
    dt = np.median(np.diff(t))
    nf = 8 * len(v)
    S_ = np.abs(np.fft.rfft(v * np.hanning(len(v)), nf))
    fr = np.fft.rfftfreq(nf, dt)
    k = S_[1:].argmax() + 1
    a, b, c = np.log(S_[k - 1:k + 2])
    f = (k + 0.5 * (a - c) / (a - 2 * b + c)) * (fr[1] - fr[0])

    def sse(ff):
        M = np.column_stack([np.sin(2 * np.pi * ff * t), np.cos(2 * np.pi * ff * t), np.ones_like(t)])
        return np.sum((M @ np.linalg.lstsq(M, cols[0], rcond=None)[0] - cols[0]) ** 2)
    for sp in (2e-3, 2e-4, 2e-5):
        g = f * (1 + np.linspace(-sp, sp, 41))
        f = g[np.argmin([sse(x) for x in g])]
    M = np.column_stack([np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t), np.ones_like(t)])
    return f, [complex(*np.linalg.lstsq(M, c_, rcond=None)[0][:2]) for c_ in cols]


datasets = {}
t26 = pd.read_csv(TASK26).dropna(subset=["Zin_ohm"])
t26 = t26[t26.parity_ok.astype(bool)].sort_values("n")
datasets["A: Task 2.6 (R_T fitted)"] = dict(
    n=t26.n.to_numpy(), f=t26.f_n.to_numpy(),
    Z=t26.Zin_ohm.to_numpy() * np.exp(1j * np.radians(t26.Zin_deg.to_numpy())), RT=None)

term = {}
for folder, rt in TERM_DIRS.items():
    rows = []
    for p in sorted(glob.glob(os.path.join(BASE, folder, "*.CSV"))):
        f, (P1, P2, P3) = fit_phasors(p)
        rows.append((int(re.search(r"N(\d+)", os.path.basename(p))[1]), f, P1 / ((P3 - P1) / R_IN)))
    rows.sort()
    term[folder] = dict(n=np.array([r[0] for r in rows]), f=np.array([r[1] for r in rows]),
                        Z=np.array([r[2] for r in rows]), RT=rt - LEAD)
datasets["B: session 3 matched (R_T measured)"] = dict(term["matched_termination_control_data"])

# ============================================================== 1-2. reference + S
# ---- Z0 from the three terminations together
def z0_resid(x):
    r = []
    for ds in term.values():
        low = ds["f"] < F_FIT_MAX
        Zm, _ = response(ds["f"][low], *uniform_line(x[0]), loss, ds["RT"])
        q = np.log(ds["Z"][low] / Zm)
        r += [q.real, q.imag]
    return np.concatenate(r)


_s = least_squares(z0_resid, [135.0], x_scale="jac")
Z0_FIT = _s.x[0]
DZ0 = np.sqrt(np.linalg.pinv(_s.jac.T @ _s.jac)[0, 0] * np.sum(_s.fun ** 2) / max(1, len(_s.fun) - 1))
print(f"\nZ0 from the three terminations (f < {F_FIT_MAX/1e3:.0f} kHz): {Z0_FIT:.1f} ± {DZ0:.1f} ohm")


def fit_reference(ds):
    if ds["RT"] is not None:
        return Z0_FIT, DZ0, ds["RT"], 0.1
    low = ds["f"] < F_FIT_MAX

    def resid(x):
        Zm, _ = response(ds["f"][low], *uniform_line(Z0_FIT), loss, x[0])
        r = np.log(ds["Z"][low] / Zm)
        return np.concatenate([r.real, r.imag])
    s_ = least_squares(resid, [150.0], x_scale="jac")
    drt = np.sqrt(np.linalg.pinv(s_.jac.T @ s_.jac)[0, 0] * np.sum(s_.fun ** 2) / max(1, len(s_.fun) - 1))
    return Z0_FIT, DZ0, s_.x[0], drt


def S_of(Zmeas, f, z0, rt):
    Zref, _ = response(f, *uniform_line(z0), loss, rt)
    return np.sqrt(np.mean(np.log(np.abs(Zmeas) / np.abs(Zref)) ** 2))


print("\nREFERENCE (uniform line + measured loss) AND SWING MEASURE S")
meas_S = {}
for name, ds in datasets.items():
    z0, dz0, rt, drt = fit_reference(ds)
    ds.update(z0=z0, rt=rt)
    S = S_of(ds["Z"], ds["f"], z0, rt)
    idx = np.arange(len(ds["f"]))
    boot = [S_of(ds["Z"][b], ds["f"][b], z0, rt) for b in
            (rng.choice(idx, len(idx)) for _ in range(N_BOOT))]
    dS_boot = np.std(boot)
    dS_rt = 0.5 * abs(S_of(ds["Z"], ds["f"], z0, rt + drt) - S_of(ds["Z"], ds["f"], z0, rt - drt))
    dS_z0 = 0.5 * abs(S_of(ds["Z"], ds["f"], z0 + dz0, rt) - S_of(ds["Z"], ds["f"], z0 - dz0, rt))
    dS = np.sqrt(dS_boot ** 2 + dS_rt ** 2 + dS_z0 ** 2)
    S_old = np.sqrt(np.mean(np.log(np.abs(ds["Z"]) / rt) ** 2))
    meas_S[name] = (S, dS)
    print(f"  {name}")
    print(f"    {len(ds['f'])} phase points; R_T = {rt:.1f} ± {drt:.1f} ohm "
          f"({'fitted' if ds['RT'] is None else 'measured'}), Z0 = {z0:.1f} ± {dz0:.1f} ohm")
    print(f"    S = {S:.3f} ± {dS:.3f}   (bootstrap {dS_boot:.3f}, R_T {dS_rt:.3f}, Z0 {dS_z0:.3f})")
    print(f"    for comparison, the old definition rms ln(|Z|/R_T) = {S_old:.3f}")

# ============================================================== 3. Monte Carlo
print(f"\nMONTE CARLO ({N_MC} random lines per level; L uniform within ±20t %, C within ±10t %)")
mc, infer = {}, {}
for name, ds in datasets.items():
    mc[name] = {}
    ns = ds["n"]
    for t in T_LEVELS:
        Ss, ex = [], None
        for _ in range(N_MC if t > 0 else 1):
            L, Cn = disordered_line(ds["z0"], t)
            nn, f, Z = phase_points(L, Cn, ds["rt"], ns)
            if len(nn) < 0.8 * len(ns):
                continue
            Ss.append(S_of(Z, f, ds["z0"], ds["rt"]))
            if ex is None:
                ex = (f, Z)
        mc[name][t] = (np.array(Ss), ex)
    S, dS = meas_S[name]
    print(f"  {name}: measured S = {S:.3f} ± {dS:.3f}")
    print(f"    {'t':>5s} {'sigma_sqrtLC/comp':>18s} {'median S':>9s} {'16-84 %':>14s} {'P(S_sim >= S_meas)':>19s}")
    for t in T_LEVELS:
        Ss = mc[name][t][0]
        sig = 0.5 * np.hypot(0.20 * t, 0.10 * t) / np.sqrt(3)   # std of a uniform distribution
        print(f"    {t:5.2f} {sig*100:17.1f}% {np.median(Ss):9.3f} "
              f"{np.percentile(Ss,16):6.3f}-{np.percentile(Ss,84):6.3f} {np.mean(Ss >= S):19.2f}")
    # disorder levels whose 16-84 % range contains the measured S
    tt = np.array(T_LEVELS)
    med = np.array([np.median(mc[name][t][0]) for t in tt])
    lo = np.array([np.percentile(mc[name][t][0], 16) for t in tt])
    hi = np.array([np.percentile(mc[name][t][0], 84) for t in tt])
    t_best = np.interp(S, med, tt)                  # median curve equals the measured S
    t_lo = np.interp(S, hi, tt)                     # range: measured S inside the 16-84 % band
    t_hi = np.interp(S, lo, tt)
    sig = lambda t: 0.5 * np.hypot(0.20 * t, 0.10 * t) / np.sqrt(3)
    print(f"    -> best t = {t_best:.2f} (16-84 % range {t_lo:.2f}-{t_hi:.2f}), i.e. a spread in "
          f"sqrt(LC) per component of {sig(t_best)*100:.1f} % ({sig(t_lo)*100:.1f}-{sig(t_hi)*100:.1f} %)")
    infer[name] = (t_best, t_lo, t_hi)

# ============================================================== plots
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
cols = {list(datasets)[0]: "k", list(datasets)[1]: "#2c6fbb"}
for name, ds in datasets.items():
    ax[0].plot(ds["f"] / 1e3, np.abs(ds["Z"]), "o-", color=cols[name], ms=4, lw=1, label=f"Measured, {name}")
    Zr, _ = response(ds["f"], *uniform_line(ds["z0"]), loss, ds["rt"])
    ax[0].plot(ds["f"] / 1e3, np.abs(Zr), "s--", color=cols[name], ms=3, lw=1, alpha=0.7,
               label=f"Uniform line + measured loss, same frequencies (R_T = {ds['rt']:.0f} Ω)")
name0 = list(datasets)[1]
for j, t in enumerate([0.5, 1.0]):
    f_ex, Z_ex = mc[name0][t][1]
    ax[0].plot(f_ex / 1e3, np.abs(Z_ex), ".:", ms=4, lw=0.8, color=["#e67e22", "#c0392b"][j],
               label=f"Example random line, t = {t}")
ax[0].set_yscale("log")
ax[0].set_xlabel("Frequency (kHz)")
ax[0].set_ylabel(r"$|Z_\mathrm{in}|$ at node 0 ($\Omega$)")
ax[0].set_title(r"$|Z_\mathrm{in}|$ at the phase points")
ax[0].grid(alpha=0.3, which="both")
ax[0].legend(fontsize=7.5)

for name, ds in datasets.items():
    tt = np.array(T_LEVELS)
    med = np.array([np.median(mc[name][t][0]) for t in tt])
    lo = np.array([np.percentile(mc[name][t][0], 16) for t in tt])
    hi = np.array([np.percentile(mc[name][t][0], 84) for t in tt])
    ax[1].fill_between(tt, lo, hi, color=cols[name], alpha=0.15)
    ax[1].plot(tt, med, "o-", color=cols[name], label=f"Monte Carlo median, {name}")
    S, dS = meas_S[name]
    ax[1].axhspan(S - dS, S + dS, color=cols[name], alpha=0.12, hatch="//")
    ax[1].axhline(S, color=cols[name], ls="--", lw=1.2, label=f"Measured S = {S:.2f} ± {dS:.2f}")
for name, (tb, tl, th) in infer.items():
    ax[1].axvspan(tl, th, color=cols[name], alpha=0.08)
    ax[1].axvline(tb, color=cols[name], ls=":", lw=1)
ax[1].set_xlabel("Disorder t (fraction of rated tolerance: L ±20t %, C ±10t %)")
ax[1].set_ylabel(r"S = rms ln($|Z_\mathrm{meas}|/|Z_\mathrm{uniform}|$)")
ax[1].set_title("How much disorder is needed to produce the measured swings?\n(bands: 16-84 % of simulated lines)")
ax[1].grid(alpha=0.3)
ax[1].legend(fontsize=7.5)
fig.tight_layout()
fig.savefig(os.path.join(RUN_DIR, "reflections.png"), dpi=160)

print(f"\nSaved to {RUN_DIR}")
sys.stdout = sys.__stdout__
_log.close()
