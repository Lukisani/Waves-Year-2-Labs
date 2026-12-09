"""
Extension, session 3 - measuring the loss R(f) of the inductors.

Idea: ideal inductors and capacitors store energy but do not dissipate it, however
much their values vary from section to section. So the power lost in the line,

    P_loss = P_in - P_out,  P_in  = 1/2 Re(V_0 I_0*),  P_out = 1/2 |V_40|^2 / R_T,

comes only from the resistive loss. The efficiency eta = P_out / P_in is therefore a
measure of R(f) that is largely insensitive to component disorder (unlike Z_in).
Here I_0 = (V_3 - V_1) / R_IN from the C1 and C3 phasors.

Candidate loss mechanisms (each fitted, then compared by their rms residual):
  copper (DC)          R_DC, fixed by the multimeter
  skin effect          series R ~ sqrt(f)       (current crowds to the wire surface)
  core hysteresis      series R ~ f             (energy lost each magnetisation cycle)
  core eddy currents   series R ~ f^2           (currents induced in the core; the
                                                 winding proximity effect also gives ~f^2
                                                 at these frequencies - not separable here)
  capacitor dielectric shunt conductance G = w C tan(delta)
  Steinmetz power law  series R ~ f^p           (empirical core-loss law)
and combinations of these.

The efficiency at the 20 control frequencies, for three terminations (matched,
~75 ohm, ~300 ohm), is fitted with a uniform lossy-line transfer-matrix model,
R(f) = R_DC + extra(f), with R_DC fixed by the multimeter. Several forms are compared.

Inputs (folders next to this script):
    matched_termination_control_data/  M-N<n>.CSV      matched termination
    Termination=75_data/               T75-N<n>.CSV    R_T ~ 75 ohm
    Termination=300_data/              T300-N<n>.CSV   R_T ~ 300 ohm
Every run writes to a new folder <OUTPUT_DIR>/run_<date>_<time>/ with
ext2_results.txt and the plots.
"""
import os
import sys
import glob
import re
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

# ============================================================== settings
BASE = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE, "ext2_output")
SETS = {                      # folder: (label, R_T measured, ohm)
    "matched_termination_control_data": ("matched", 142.8),
    "Termination=75_data": ("~75 ohm", 70.6),
    "Termination=300_data": ("~300 ohm", 299.8),
}
LEAD = 0.03                   # multimeter lead resistance (ohm)
R_IN = 99.6                   # board input resistor (measured)
R_LINE_DC = 20.0              # node 0 -> node 40 (measured, includes leads)
R_GEN = 50.0
N_SEC = 40
SQRT_LC = 2.1141e-6           # from the dispersion fit (Tasks 2.6-2.7)
Z0_SCAN = [125.0, 135.0, 145.0]   # line impedance values to test robustness

R_DC = (R_LINE_DC - LEAD) / N_SEC
R_DC_ERR = 0.1 / N_SEC         # ~0.1 ohm multimeter uncertainty on the 20 ohm reading
F0 = 1e5                      # reference frequency for the coefficients (100 kHz)
# name: (number of parameters, series R(f, a), dielectric tan(delta)(a), short description)
MODELS = {
    "Copper only (DC)":           (0, lambda f, a: R_DC + 0 * f,                         lambda a: 0.0, "R = R_DC"),
    "Copper + skin effect":       (1, lambda f, a: R_DC + a[0] * np.sqrt(f / F0),        lambda a: 0.0, "R_DC + a sqrt(f)"),
    "Copper + hysteresis":        (1, lambda f, a: R_DC + a[0] * (f / F0),               lambda a: 0.0, "R_DC + a f"),
    "Copper + eddy current":      (1, lambda f, a: R_DC + a[0] * (f / F0) ** 2,          lambda a: 0.0, "R_DC + a f^2"),
    "Copper + dielectric":        (1, lambda f, a: R_DC + 0 * f,                         lambda a: a[0], "R_DC, G = w C tan(d)"),
    "Hysteresis + eddy":          (2, lambda f, a: R_DC + a[0] * (f / F0) + a[1] * (f / F0) ** 2, lambda a: 0.0, "R_DC + a f + b f^2"),
    "Skin + eddy":                (2, lambda f, a: R_DC + a[0] * np.sqrt(f / F0) + a[1] * (f / F0) ** 2, lambda a: 0.0, "R_DC + a sqrt(f) + b f^2"),
    "Hysteresis + eddy + dielectric": (3, lambda f, a: R_DC + a[0] * (f / F0) + a[1] * (f / F0) ** 2, lambda a: a[2], "R_DC + a f + b f^2, tan(d)"),
}
X0 = {1: [1.0], 2: [1.0, 1.0], 3: [1.0, 1.0, 0.01]}

    # "Steinmetz power law":        (2, lambda f, a: R_DC + a[0] * (f / F0) ** a[1],       lambda a: 0.0, "R_DC + A f^p"),   # not in use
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


_log = open(os.path.join(RUN_DIR, "ext2_results.txt"), "w", encoding="utf-8")
sys.stdout = Tee(sys.__stdout__, _log)
out = lambda name: os.path.join(RUN_DIR, name)
print("Extension session 3: loss measurement -", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
print(f"R_DC = ({R_LINE_DC} - {LEAD}) / {N_SEC} = {R_DC:.4f} ohm per inductor; "
      f"R_IN = {R_IN} ohm; R_T = " + ", ".join(f"{v[1]-LEAD:.2f}" for v in SETS.values()))


# ============================================================== fitting helpers
def fit_phasors(path):
    d = pd.read_csv(path)
    t = d.iloc[:, 0].to_numpy(float)
    t = t - t.mean()
    cols = [d.iloc[:, i].to_numpy(float) for i in (1, 2, 3)]
    v = cols[0] - cols[0].mean()
    dt = np.median(np.diff(t))
    nf = 8 * len(v)
    S = np.abs(np.fft.rfft(v * np.hanning(len(v)), nf))
    fr = np.fft.rfftfreq(nf, dt)
    k = S[1:].argmax() + 1
    a, b, c = np.log(S[k - 1:k + 2])
    f = (k + 0.5 * (a - c) / (a - 2 * b + c)) * (fr[1] - fr[0])

    def sse(ff):
        M = np.column_stack([np.sin(2 * np.pi * ff * t), np.cos(2 * np.pi * ff * t), np.ones_like(t)])
        return np.sum((M @ np.linalg.lstsq(M, cols[0], rcond=None)[0] - cols[0]) ** 2)
    for sp in (2e-3, 2e-4, 2e-5):
        g = f * (1 + np.linspace(-sp, sp, 41))
        f = g[np.argmin([sse(x) for x in g])]
    M = np.column_stack([np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t), np.ones_like(t)])
    return f, [complex(*np.linalg.lstsq(M, c_, rcond=None)[0][:2]) for c_ in cols]


def line(f, L, Cn, Rf, RT, tand=0.0):
    """LC ladder: V_m/V_0 (m = 0..40) and Z_in at node 0.
    Rf(f): series loss per inductor; tand: capacitor loss tangent (shunt G = w C tand)."""
    f = np.atleast_1d(np.asarray(f, float))
    w = 2 * np.pi * f
    R = Rf(f)
    Y = lambda Cj: 1j * w * Cj * (1 - 1j * tand)
    V = np.zeros((len(f), N_SEC + 1), complex)
    V[:, N_SEC] = 1
    I = V[:, N_SEC] * ((0 if np.isinf(RT) else 1 / RT) + Y(Cn[N_SEC]))
    for i in range(N_SEC, 0, -1):
        V[:, i - 1] = V[:, i] + I * (R + 1j * w * L[i - 1])
        I = I + Y(Cn[i - 1]) * V[:, i - 1]
    return V / V[:, [0]], V[:, 0] / I


def uniform(z0):
    L = np.full(N_SEC, SQRT_LC * z0)
    C = np.full(N_SEC + 1, SQRT_LC / z0)
    C[0] = C[-1] = SQRT_LC / z0 / 2
    return L, C


# ============================================================== 1. data + efficiency
rows = []
for folder, (label, rt) in SETS.items():
    for p in sorted(glob.glob(os.path.join(BASE, folder, "*.CSV"))):
        n = int(re.search(r"N(\d+)", os.path.basename(p))[1])
        f, (P1, P2, P3) = fit_phasors(p)
        I0 = (P3 - P1) / R_IN
        P_in = 0.5 * np.real(P1 * np.conj(I0))
        P_out = 0.5 * abs(P2) ** 2 / (rt - LEAD)
        rows.append(dict(set=label, RT=rt - LEAD, n=n, f=f, eta=P_out / P_in,
                         Zin=abs(P1 / I0), emf=abs(P3 + R_GEN * I0)))
d = pd.DataFrame(rows).sort_values(["set", "n"])
d.to_csv(out("ext2_efficiency.csv"), index=False)
print(f"\nGenerator EMF: {d.emf.mean():.3f} V (range {d.emf.min():.3f}-{d.emf.max():.3f})")
print("\nMeasured efficiency eta = P_out / P_in:")
print(d.pivot_table(index="n", columns="set", values="eta").round(3).to_string())


# ============================================================== 2. fit loss models
def eta_model(f, z0, Rf, rt, tand=0.0):
    L, C = uniform(z0)
    V, Z = line(f, L, C, Rf, rt, tand)
    return (np.abs(V[:, N_SEC]) ** 2 / rt) / np.real(1 / np.conj(Z))


def fit_model(name, z0):
    k, Rfun, tdfun, _ = MODELS[name]

    def resid(x):
        return np.concatenate([np.log(g.eta.to_numpy() /
                                      eta_model(g.f.to_numpy(), z0, lambda ff: Rfun(ff, x), g.RT.iloc[0], tdfun(x)))
                               for _, g in d.groupby("set")])
    if k == 0:
        return np.array([]), np.array([]), resid([])
    with np.errstate(all="ignore"):
        s_ = least_squares(resid, X0[k], bounds=(np.zeros(k), np.full(k, np.inf)), x_scale="jac")
    dof = len(s_.fun) - k
    e = np.sqrt(np.diag(np.linalg.pinv(s_.jac.T @ s_.jac) * np.sum(s_.fun ** 2) / dof))
    return s_.x, e, s_.fun


npts = len(d)
results = {}
for z0 in Z0_SCAN:
    for name in MODELS:
        x, e, r = fit_model(name, z0)
        results[(z0, name)] = dict(x=x, e=e, rms=np.sqrt(np.mean(r ** 2)))

print(f"\nLOSS-MODEL COMPARISON ({npts} points: 20 frequencies x 3 terminations)")
print("residual = ln(eta_meas / eta_model); rms 0.22 means the model is typically 22 % off;")
print("k = number of fitted parameters (more parameters always lower the rms a little)")
for z0 in Z0_SCAN:
    print(f"\n  Z0 = {z0:.0f} ohm")
    print(f"    {'model':32s} {'k':>2s} {'rms':>6s}   fitted parameters")
    for name in sorted(MODELS, key=lambda m: results[(z0, m)]["rms"]):
        rr = results[(z0, name)]
        par = ", ".join(f"{v:.3g} ± {ev:.2g}" for v, ev in zip(rr["x"], rr["e"])) or "-"
        print(f"    {name:32s} {MODELS[name][0]:2d} {rr['rms']:6.3f}   {par}")

z_mid = Z0_SCAN[len(Z0_SCAN) // 2]
# ps = [results[(z, "Steinmetz power law")]["x"][1] for z in Z0_SCAN]
# pe = results[(z_mid, "Steinmetz power law")]["e"][1]
# print(f"\nSteinmetz exponent p = {np.mean(ps):.2f} ± {pe:.2f} (fit) ± {(max(ps)-min(ps))/2:.2f} (Z0 range)") # not in use
# hb = results[(z_mid, "Hysteresis + eddy")]
# Rh, Re = hb["x"][0], hb["x"][1]
# print(f"Hysteresis + eddy at Z0 = {z_mid:.0f}: at 100 kHz, hysteresis {Rh:.2f} ohm vs eddy/proximity {Re:.2f} ohm per inductor")
# print("Note: the f^2 term cannot distinguish core eddy currents from the winding proximity")
# print("effect; the data identify the frequency scaling, not a unique physical mechanism.")

# ============================================================== 2b. "measured" R(f)
# At each frequency and termination, find the single loss resistance R for which the
# uniform lossy model reproduces the measured efficiency exactly (model-assisted
# measurement of R at that frequency; no assumption about the frequency dependence).
from scipy.optimize import brentq
rows = []
for _, r_ in d.iterrows():  # iterates through one capture at a time, r_ holds measured efficiency eta, frequency f and termination RT
    g = lambda R: np.log(r_.eta / eta_model(np.array([r_.f]), z_mid, lambda q: R + 0 * q, r_.RT)[0]) # the function whose root we want ( g(R) = ln[eff_measured / eff_model(R)])
    # eta_model(...) builds a uniform line with Z_0 = 135ohms and this capture's R_T, with every inductor having loss R, and returns its efficieny at this frequency (transfer matrices, walked back from the load)
    # lambda q: R + 0 * q is the loss model, a constant R with no frquency dependence (+0*q only makes it return array of right shape)
    # So we are trying to find R whereby g(R) = 0
    try:
        rows.append(dict(set=r_.set, n=r_.n, f=r_.f, R=brentq(g, 0.0, 60.0))) # store the R per capture
    except ValueError: #  if g(0) and g(60) have the same sign, the capture is skipped rather than crashing the script
        pass
meas_R = pd.DataFrame(rows)
meas_Rm = meas_R.groupby("n").agg(f=("f", "mean"), R=("R", "mean"), # group the measured Rs by frequency and average over the three terminations
                                  dR=("R", lambda v: np.std(v, ddof=1) / np.sqrt(len(v)))).reset_index()
meas_Rm.to_csv(out("ext2_measured_R.csv"), index=False)
print(f"\nMEASURED LOSS RESISTANCE per inductor (inverted from eta at Z0 = {z_mid:.0f} ohm; "
      "mean ± standard error over the 3 terminations):")
for _, r_ in meas_Rm.iterrows():
    print(f"  {r_.f/1e3:7.2f} kHz: R = {r_.R:5.2f} ± {r_.dR:4.2f} ohm")

# ---- fit every mechanism directly to the measured R(f) points (+ DC point)
from scipy.optimize import curve_fit
fR = np.concatenate([[0.0], meas_Rm.f.to_numpy()])
RR = np.concatenate([[R_DC], meas_Rm.R.to_numpy()])
dRR = np.concatenate([[R_DC_ERR], np.maximum(meas_Rm.dR.to_numpy(), 0.02)])


def R_equiv(name, f, a):
    """Series R per section, with any dielectric loss converted to the equivalent
    series resistance G Z0^2 = w sqrt(LC) Z0 tan(d)."""
    k, Rfun, tdfun, _ = MODELS[name]
    return Rfun(f, a) + tdfun(a) * 2 * np.pi * f * SQRT_LC * z_mid


Rfit = {}
print("\nFITS TO THE MEASURED R(f) POINTS (rms in ohm per inductor; k = number of parameters)")
for name in MODELS:
    k = MODELS[name][0]
    if k == 0:
        a, e = np.array([]), np.array([])
    else:
        with np.errstate(all="ignore"):
            a, cov = curve_fit(lambda f, *q: R_equiv(name, f, np.array(q)), fR, RR, p0=X0[k],
                               sigma=dRR, absolute_sigma=True, bounds=(0, np.inf), maxfev=20000)
        e = np.sqrt(np.diag(cov))
    rms = np.sqrt(np.mean((RR - R_equiv(name, fR, a)) ** 2))
    Rfit[name] = dict(a=a, e=e, rms=rms)
for name in sorted(MODELS, key=lambda m: Rfit[m]["rms"]):
    r_ = Rfit[name]
    par = ", ".join(f"{v:.3g} ± {ev:.2g}" for v, ev in zip(r_["a"], r_["e"])) or "-"
    print(f"  {name:32s} k={MODELS[name][0]}  rms {r_['rms']:.3f} ohm   params {par}")

# ============================================================== 3. plots
ff = np.linspace(3e3, 145e3, 300)
order = sorted(MODELS, key=lambda m: results[(z_mid, m)]["rms"])
palette = plt.cm.tab10(np.linspace(0, 1, 10))
mcol = {m: palette[i] for i, m in enumerate(MODELS)}
mls = {m: ("-" if i < 5 else "--") for i, m in enumerate(MODELS)}

# fig, axes = plt.subplots(1, 3, figsize=(17, 5.6), sharey=True)
# for ax, (lab, g), mk in zip(axes, d.groupby("set"), ("o", "s", "^")):
#     for name in order:
#         rr = results[(z_mid, name)]
#         k, Rfun, tdfun, desc = MODELS[name]
#         with np.errstate(all="ignore"):
#             y = eta_model(ff, z_mid, lambda q: Rfun(q, rr["x"]), g.RT.iloc[0], tdfun(rr["x"]))
#         ax.plot(ff / 1e3, y, mls[name], color=mcol[name], lw=1.3,
#                 label=f"{name} (k={k}): rms {rr['rms']:.2f}")
#     ax.plot(g.f / 1e3, g.eta, mk, color="k", ms=6, zorder=5, label="Measured")
#     ax.set_yscale("log")
#     ax.set_ylim(1e-3, 1.3)
#     ax.set_xlabel("Frequency (kHz)", fontsize=13)
#     ax.set_title(f"Termination {lab} (R_T = {g.RT.iloc[0]:.1f} Ω)")
#     ax.grid(alpha=0.3, which="both")
# axes[0].set_ylabel(r"Efficiency $\eta = P_\mathrm{out}/P_\mathrm{in}$", fontsize=13)
# h, l = axes[0].get_legend_handles_labels()
# fig.legend(h, l, loc="lower center", ncol=3, fontsize=8.5, frameon=False,
#            title=f"Loss models (all fitted to all {npts} points; Z0 = {z_mid:.0f} Ω).  "
#                  "rms = rms of ln(η_meas/η_model), e.g. 0.22 = typically 22 % off;  k = number of fitted parameters")
# fig.suptitle("How well does each loss mechanism describe the measured power transfer?", fontsize=13)
# fig.tight_layout(rect=(0, 0.2, 1, 0.96))
# fig.savefig(out("ext2_loss_models.png"), dpi=150)
# plt.close(fig)

fig, ax = plt.subplots(figsize=(8.5, 5.5))
ff0 = np.linspace(0, 145e3, 300)
for name in sorted(MODELS, key=lambda m: Rfit[m]["rms"]):
    ax.plot(ff0 / 1e3, R_equiv(name, ff0, Rfit[name]["a"]), mls[name], color=mcol[name], lw=1.5,
            label=f"{name} (k={MODELS[name][0]}): rms {Rfit[name]['rms']:.2f} Ω")
ax.axhline(R_DC, color="0.6", lw=0.8)
mk = {"matched": "o", "~75 ohm": "^", "~300 ohm": "s"}
# for lab, g in meas_R.groupby("set"):
#     ax.plot(g.f / 1e3, g.R, mk[lab], color="0.45", ms=4, alpha=0.6, label=f"Measured, {lab} termination")
ax.errorbar(meas_Rm.f / 1e3, meas_Rm.R, yerr=meas_Rm.dR, fmt="D", color="k", ms=5, capsize=3,
            label="Measured, mean of the 3 terminations ± s.e.", zorder=6)
ax.errorbar([0], [R_DC], yerr=[R_DC_ERR], fmt="*", color="k", ms=13, capsize=3,
            label="Measured DC (multimeter)", zorder=6)
ax.set_xlabel("Frequency (kHz)", fontsize=12)
ax.set_ylabel(r"Effective loss resistance per section ($\Omega$)", fontsize=12)
ax.set_title("Measured loss resistance and fitted mechanisms", fontsize=15)
ax.grid(alpha=0.3)
ax.legend(fontsize=11, loc="upper left")
fig.tight_layout()
fig.savefig(out("ext2_loss_resistance.png"), dpi=160)
plt.close(fig)

print(f"\nSaved to {RUN_DIR}:")
for nm in sorted(os.listdir(RUN_DIR)):
    print("  " + nm)
sys.stdout = sys.__stdout__
_log.close()
