"""
Task 2.7 - Frequency response of the lumped transmission line.

Uses the Task 2.6 outputs (copy them into the input folder):
    task26_phase_points.csv   one row per phase point n        (required)
    task26_file_fits.csv      one row per CSV file             (optional)

(a) Dispersion relation omega vs k.
      Phase points: k_n = n pi / 40,  omega_n = 2 pi f_n.
      Optional extra points from every CSV: k = phi / 40, using each file's
      fitted phase lag phi (unwrapped with its n).
      Compared with the continuum model  omega = k / sqrt(LC)  and the
      lumped model  omega = (2 / sqrt(LC)) sin(k / 2), fitted for sqrt(LC).
(b) Group velocity  v_g = d omega / dk = cos(k/2) / sqrt(LC):
      from finite differences between neighbouring phase points, and from
      the fitted curve.
(c) Phase and group velocity vs frequency on one graph, with the Task 2.5
      pulse speed for comparison.
(d) Amplitude ratio vs frequency and the cut-off frequency:
      V_out/V_in (as the script asks) and V_out/V_gen (smoother; V_gen is
      the generator signal, C3). The cut-off is estimated by extrapolating
      the steep fall of the last few points to zero transmission, and
      compared with f_c from the dispersion fit and with the theoretical
      value from Eq. (2.5), omega_c = 2 / sqrt(LC).

Every run writes into a NEW folder <OUTPUT_DIR>/run_<date>_<time>/ and
saves everything printed to task27_results.txt.
"""
import os
import sys
import glob
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# ============================================================== settings
BASE = os.path.dirname(os.path.abspath(__file__))   # the folder this script is in

DATA_DIR = os.path.join(BASE, "Task 2.7", "Task 2.7 data_input")
OUTPUT_DIR = os.path.join(BASE, "Task 2.7", "Task 2.7 data_output")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.chdir(OUTPUT_DIR)

N_SECTIONS = 40

# Nominal components and tolerances
L_NOM, C_NOM = 330e-6, 15e-9
DLC_FRAC = 0.5 * np.hypot(0.20, 0.10)          # fractional error on 1/sqrt(LC)

# Task 2.5 pulse speed (sections/s) for the comparison in (c)
V_PULSE, DV_PULSE = 4.39e5, 0.10e5

# Scale the f_n error bars by sqrt(reduced chi^2) of the dispersion fit, so
# they reflect the real point-to-point scatter (recommended: True).
INFLATE_ERRORS = True

# Use the per-file phases from task26_file_fits.csv as extra dispersion points
USE_FILE_POINTS = True

# Cut-off from the amplitude data: straight-line fit to the last N_TAIL phase
# points, extrapolated to zero transmission.
N_TAIL = 5

# Continuum comparison: fit omega = v0 k only to points with k below this
K_LOW = 0.5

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


_log = open(os.path.join(RUN_DIR, "task27_results.txt"), "w", encoding="utf-8")
sys.stdout = Tee(sys.__stdout__, _log)


def out(name):
    return os.path.join(RUN_DIR, name)


def wrap_pi(x):
    return np.angle(np.exp(1j * np.asarray(x)))


def compat(a, da, b, db):
    t = abs(a - b) / np.hypot(da, db)
    return t, ("compatible" if t < 2 else "NOT compatible at 2 sigma")


print("Task 2.7 analysis -", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
print(f"Data folder:   {DATA_DIR}")
print(f"Output folder: {RUN_DIR}\n")

# ============================================================== load data
pp_path = os.path.join(DATA_DIR, "task26_phase_points.csv")
if not os.path.exists(pp_path):
    sys.exit(f"task26_phase_points.csv not found in {DATA_DIR!r}")
pts = pd.read_csv(pp_path)
pts = pts[pts.parity_ok.astype(bool) & np.isfinite(pts.df_n)].sort_values("n")
pts = pts.reset_index(drop=True)

n = pts.n.to_numpy(float)
f = pts.f_n.to_numpy(float)
k = n * np.pi / N_SECTIONS                     # rad/section
w = 2 * np.pi * f                              # rad/s
print(f"Loaded {len(pts)} phase points (n = {int(n.min())} - {int(n.max())})")

ff_path = os.path.join(DATA_DIR, "task26_file_fits.csv")
files = None
if USE_FILE_POINTS and os.path.exists(ff_path):
    files = pd.read_csv(ff_path)
    if "n" not in files.columns:
        print("task26_file_fits.csv has no 'n' column (old version) - file points skipped")
        files = None
    else:
        # unwrap each file's phase lag to the branch nearest n*pi
        files["phi"] = files.n * np.pi + wrap_pi(files.dphi - files.n * np.pi)
        files["k"] = files.phi / N_SECTIONS
        files["w"] = 2 * np.pi * files.f
        print(f"Loaded {len(files)} per-file points from task26_file_fits.csv")
print()

# ============================================================== theory (nominal)
sq_nom = np.sqrt(L_NOM * C_NOM)
v0_nom = 1 / sq_nom
fc_nom = 1 / (np.pi * sq_nom)
dfc_nom, dv0_nom = fc_nom * DLC_FRAC, v0_nom * DLC_FRAC


def lumped_w(k, sq):
    return 2 / sq * np.sin(k / 2)


# ============================================================== (a) dispersion fit
df_raw = pts.df_n.to_numpy(float)
dw_raw = 2 * np.pi * df_raw
popt, pcov = curve_fit(lumped_w, k, w, p0=[sq_nom], sigma=dw_raw, absolute_sigma=True)
sq_fit = popt[0]
chi2_red = np.sum(((w - lumped_w(k, sq_fit)) / dw_raw) ** 2) / (len(k) - 1)
scale = max(1.0, np.sqrt(chi2_red))
dsq_fit = np.sqrt(pcov[0, 0]) * scale
v0_fit = 1 / sq_fit
dv0_fit = dsq_fit / sq_fit ** 2
fc_fit = 1 / (np.pi * sq_fit)
dfc_fit = dsq_fit / (np.pi * sq_fit ** 2)

df_use = df_raw * (scale if INFLATE_ERRORS else 1.0)
dw_use = 2 * np.pi * df_use

# continuum fit to the low-k points only
low = k < K_LOW
pc, cc = curve_fit(lambda k, v: v * k, k[low], w[low], p0=[v0_nom],
                   sigma=dw_use[low], absolute_sigma=True)
v0_cont, dv0_cont = pc[0], np.sqrt(cc[0, 0])

print("(a) DISPERSION RELATION")
print("  Lumped-line fit  omega = (2/sqrt(LC)) sin(k/2):")
print(f"    sqrt(LC)        = {sq_fit*1e6:.4f} ± {dsq_fit*1e6:.4f} µs")
print(f"    v0 = 1/sqrt(LC) = ({v0_fit/1e5:.3f} ± {dv0_fit/1e5:.3f}) x 10^5 sections/s")
print(f"    omega_c         = ({2*v0_fit/1e5:.3f} ± {2*dv0_fit/1e5:.3f}) x 10^5 rad/s"
      f"  ->  f_c = {fc_fit/1e3:.2f} ± {dfc_fit/1e3:.2f} kHz")
print(f"    reduced chi^2   = {chi2_red:.2f}  (errors scaled by {scale:.2f})")
print(f"  Continuum fit  omega = v0 k  (k < {K_LOW} rad/section, {low.sum()} points):")
print(f"    v0              = ({v0_cont/1e5:.3f} ± {dv0_cont/1e5:.3f}) x 10^5 sections/s")
w_cont_top = v0_cont * k[-1]
print(f"    at the highest measured k = {k[-1]:.3f} rad/section the continuum model "
      f"predicts f = {w_cont_top/2/np.pi/1e3:.1f} kHz vs measured {f[-1]/1e3:.1f} kHz")
print(f"  Nominal components: sqrt(LC) = {sq_nom*1e6:.3f} µs, "
      f"f_c = {fc_nom/1e3:.1f} ± {dfc_nom/1e3:.1f} kHz")

fig, ax = plt.subplots(figsize=(7.5, 5.2))
kk = np.linspace(0, np.pi, 400)
ax.fill_between(kk, lumped_w(kk, sq_nom) * (1 - DLC_FRAC) / 1e5,
                lumped_w(kk, sq_nom) * (1 + DLC_FRAC) / 1e5,
                color="0.6", alpha=0.15, lw=0, label="Nominal components ±1σ")
ax.plot(kk, lumped_w(kk, sq_fit) / 1e5, "-", color="#c0392b", lw=1.5,
        label=rf"Lumped fit: $\omega = (2/\sqrt{{LC}})\sin(k/2)$, "
              rf"$\sqrt{{LC}}$ = {sq_fit*1e6:.3f} µs")
ax.plot(kk, v0_cont * kk / 1e5, ":", color="0.3", lw=1.5,
        label=r"Continuum: $\omega = k/\sqrt{LC}$ (fit to low $k$)")
ax.axhline(2 * v0_fit / 1e5, color="#c0392b", ls="--", lw=0.8, alpha=0.6)
ax.text(0.05, 2 * v0_fit / 1e5, r"  $\omega_c = 2/\sqrt{LC}$", va="bottom",
        color="#c0392b", fontsize=9)
if files is not None:
    ax.plot(files.k, files.w / 1e5, ".", color="#7fa8d6", ms=4, zorder=2,
            label=r"Every CSV: $k = \phi/40$ (fitted phase)")
ax.errorbar(k, w / 1e5, yerr=dw_use / 1e5, fmt="o", color="#2c6fbb", ms=4.5,
            capsize=2, zorder=3, label=r"Phase points: $k_n = n\pi/40$")
ax.set_xlabel(r"Wavenumber $k$ (rad/section)", fontsize=12)
ax.set_ylabel(r"Angular frequency $\omega$ ($10^5$ rad/s)", fontsize=12)
ax.set_title("Dispersion relation of the lumped transmission line", fontsize=13)
ax.set_xlim(0, np.pi)
ax.set_xticks([0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi])
ax.set_xticklabels(["0", r"$\pi/4$", r"$\pi/2$", r"$3\pi/4$", r"$\pi$"])
ax.set_ylim(0, None)
ax.grid(alpha=0.3)
ax.legend(fontsize=8.5, loc="upper left")
fig.tight_layout()
fig.savefig(out("task27a_dispersion.png"), dpi=170)
plt.close(fig)

# residuals plot
fig, ax = plt.subplots(figsize=(7.5, 3))
ax.axhline(0, color="#c0392b", lw=1)
ax.errorbar(k, (w - lumped_w(k, sq_fit)) / (2 * np.pi * 1e3), yerr=df_use / 1e3,
            fmt="o", color="#2c6fbb", ms=4, capsize=2)
ax.set_xlabel(r"$k$ (rad/section)", fontsize=11)
ax.set_ylabel(r"$f - f_{\mathrm{fit}}$ (kHz)", fontsize=11)
ax.set_title("Residuals of the lumped-line fit", fontsize=12)
ax.set_xlim(0, np.pi)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(out("task27a_residuals.png"), dpi=170)
plt.close(fig)

# ============================================================== (b) group velocity
dk = np.diff(k)
vg_fd = np.diff(w) / dk                                    # finite differences
dvg_fd = np.hypot(dw_use[1:], dw_use[:-1]) / dk
k_mid = 0.5 * (k[1:] + k[:-1])
f_mid = 0.5 * (f[1:] + f[:-1])
vg_model_mid = v0_fit * np.cos(k_mid / 2)

print("\n(b) GROUP VELOCITY")
print("  Differentiating the lumped dispersion relation:")
print("    v_g = d omega/dk = (1/sqrt(LC)) cos(k/2) = v0 sqrt(1 - (f/f_c)^2)")
print("    -> v_g = v0 at k = 0 and v_g = 0 at the cut-off (k = pi)")
print("  Finite differences between neighbouring phase points, "
      "v_g = (omega_{n+1} - omega_n)/(k_{n+1} - k_n):")
print("     k_mid    f_mid (kHz)   v_g data (1e5 sec/s)   v_g model")
for i in range(len(vg_fd)):
    print(f"    {k_mid[i]:6.3f}   {f_mid[i]/1e3:8.2f}      "
          f"{vg_fd[i]/1e5:6.2f} ± {dvg_fd[i]/1e5:4.2f}           {vg_model_mid[i]/1e5:6.2f}")
chi2_vg = np.sum(((vg_fd - vg_model_mid) / dvg_fd) ** 2) / len(vg_fd)
print(f"  reduced chi^2 of finite differences vs model = {chi2_vg:.2f}")

# ============================================================== (c) v_p and v_g vs f
vp = w / k                                                  # = 80 f_n / n
dvp = dw_use / k

ff = np.linspace(0, fc_fit * 0.9999, 500)
x = ff / fc_fit
vp_model = v0_fit * np.where(x > 0, x / np.where(x > 0, np.arcsin(x), 1), 1)
vg_model = v0_fit * np.sqrt(1 - x ** 2)

print("\n(c) PHASE AND GROUP VELOCITY")
print("  v_p = omega/k = v0 sin(k/2)/(k/2)  ->  v0 at low f, (2/pi) v0 at cut-off")
print("  v_g = d omega/dk                   ->  v0 at low f, 0 at cut-off")
print(f"  Lowest phase point (f = {f[0]/1e3:.3f} kHz): "
      f"v_p = ({vp[0]/1e5:.3f} ± {dvp[0]/1e5:.3f}) x 10^5 sections/s")
print(f"  Highest phase point (f = {f[-1]/1e3:.1f} kHz): "
      f"v_p = ({vp[-1]/1e5:.3f} ± {dvp[-1]/1e5:.3f}) x 10^5 sections/s "
      f"(model {v0_fit*np.sin(k[-1]/2)/(k[-1]/2)/1e5:.3f})")
t, verdict = compat(v0_fit, dv0_fit, V_PULSE, DV_PULSE)
print(f"  Low-frequency limit v0 (fit)      = ({v0_fit/1e5:.3f} ± {dv0_fit/1e5:.3f}) x 10^5")
print(f"  Task 2.5 pulse speed              = ({V_PULSE/1e5:.2f} ± {DV_PULSE/1e5:.2f}) x 10^5")
print(f"  difference = {100*(v0_fit-V_PULSE)/V_PULSE:.1f} %,  {t:.1f} sigma -> {verdict}")
t2, verdict2 = compat(v0_fit, dv0_fit, v0_nom, dv0_nom)
print(f"  Nominal 1/sqrt(LC)                = ({v0_nom/1e5:.2f} ± {dv0_nom/1e5:.2f}) x 10^5"
      f"  -> {t2:.2f} sigma, {verdict2}")

fig, ax = plt.subplots(figsize=(7.5, 5.2))
ax.plot(ff / 1e3, vp_model / 1e5, "-", color="#2c6fbb", lw=1.4,
        label=r"$v_p$ model: $v_0\,\sin(k/2)/(k/2)$")
ax.plot(ff / 1e3, vg_model / 1e5, "-", color="#c0392b", lw=1.4,
        label=r"$v_g$ model: $v_0\sqrt{1-(f/f_c)^2}$")
ax.errorbar(f / 1e3, vp / 1e5, yerr=dvp / 1e5, fmt="o", color="#2c6fbb", ms=4,
            capsize=2, label=r"$v_p = \omega_n/k_n$ (data)")
ax.errorbar(f_mid / 1e3, vg_fd / 1e5, yerr=dvg_fd / 1e5, fmt="s", color="#c0392b",
            ms=4, capsize=2, label=r"$v_g = \Delta\omega/\Delta k$ (data)")
ax.axhspan((V_PULSE - DV_PULSE) / 1e5, (V_PULSE + DV_PULSE) / 1e5, xmin=0, xmax=0.12,
           color="0.4", alpha=0.25, lw=0)
ax.text(1, (V_PULSE - DV_PULSE) / 1e5 - 0.05, "pulse speed\n(Task 2.5)", fontsize=8,
        va="top", color="0.3")
ax.axvline(fc_fit / 1e3, color="0.4", ls="--", lw=0.8)
ax.text(fc_fit / 1e3, 0.2, r" $f_c$", fontsize=10, color="0.3")
ax.set_xlabel("Frequency $f$ (kHz)", fontsize=12)
ax.set_ylabel(r"Velocity ($10^5$ sections/s)", fontsize=12)
ax.set_title("Phase and group velocity", fontsize=13)
ax.set_xlim(0, fc_fit / 1e3 * 1.05)
ax.set_ylim(0, v0_fit / 1e5 * 1.2)
ax.grid(alpha=0.3)
ax.legend(fontsize=9, loc="lower left")
fig.tight_layout()
fig.savefig(out("task27c_velocities.png"), dpi=170)
plt.close(fig)

# ============================================================== (d) amplitude ratio + cut-off
print("\n(d) AMPLITUDE RATIO AND CUT-OFF FREQUENCY")


def tail_cutoff(fv, r, dr, label):
    """Straight-line fit to the last N_TAIL points, extrapolated to r = 0."""
    sel = np.argsort(fv)[-N_TAIL:]
    x, y, s = fv[sel], r[sel], dr[sel]
    (a, b), cov = np.polyfit(x, y, 1, w=1 / s, cov="unscaled")
    resid = y - (a * x + b)
    chi = np.sum((resid / s) ** 2) / max(1, len(x) - 2)
    cov = cov * max(1.0, chi)                       # inflate if scatter is larger
    x0 = -b / a
    J = np.array([b / a ** 2, -1 / a])              # d x0 / d(a, b)
    dx0 = np.sqrt(J @ cov @ J)
    print(f"  {label}: line through last {N_TAIL} points "
          f"({x.min()/1e3:.1f}-{x.max()/1e3:.1f} kHz) reaches zero at "
          f"f = {x0/1e3:.1f} ± {dx0/1e3:.1f} kHz")
    return x0, dx0, (a, b), x


ratio = pts.ratio.to_numpy(float)
dratio = np.maximum(pts.dratio.to_numpy(float), 1e-3)
fc_r1, dfc_r1, line1, x1 = tail_cutoff(f, ratio, dratio, "V_out/V_in ")

have_gen = "ratio_out_gen" in pts and pts.ratio_out_gen.notna().sum() >= N_TAIL
if have_gen:
    g = pts.ratio_out_gen.notna().to_numpy()
    rg = pts.ratio_out_gen.to_numpy(float)
    drg = np.maximum(pts.get("dratio_out_gen", pd.Series(np.zeros(len(pts)))).to_numpy(float), 1e-3)
    fc_r2, dfc_r2, line2, x2 = tail_cutoff(f[g], rg[g], drg[g], "V_out/V_gen")
    fc_amp, dfc_amp, amp_label = fc_r2, dfc_r2, "V_out/V_gen"
else:
    fc_amp, dfc_amp, amp_label = fc_r1, dfc_r1, "V_out/V_in"

print(f"  Last frequency with a measurable output: {f[-1]/1e3:.1f} kHz "
      f"(V_out/V_in = {ratio[-1]:.3f}) -> a lower limit on the cut-off")
print(f"\n  Cut-off estimates:")
print(f"    amplitude ({amp_label} extrapolation) = {fc_amp/1e3:.1f} ± {dfc_amp/1e3:.1f} kHz")
print(f"    dispersion fit, f_c = 1/(pi sqrt(LC)) = {fc_fit/1e3:.2f} ± {dfc_fit/1e3:.2f} kHz")
print(f"    theory, Eq. (2.5) with nominal L, C   = {fc_nom/1e3:.1f} ± {dfc_nom/1e3:.1f} kHz")
print(f"      (Z0 = sqrt(L/C)/sqrt(1 - omega^2 LC/4) becomes infinite/imaginary at "
      f"omega_c = 2/sqrt(LC))")
for lab, a, da in (("amplitude vs theory", fc_amp, dfc_amp),
                   ("amplitude vs dispersion fit", fc_amp, dfc_amp),
                   ("dispersion fit vs theory", fc_fit, dfc_fit)):
    ref, dref = (fc_nom, dfc_nom) if "theory" in lab.split("vs")[1] else (fc_fit, dfc_fit)
    t, verdict = compat(a, da, ref, dref)
    print(f"    {lab:30s}: {t:5.2f} sigma -> {verdict}")

fig, ax = plt.subplots(figsize=(7.5, 5))
ax.errorbar(f / 1e3, ratio, yerr=dratio, fmt="o", color="#2c6fbb", ms=4, capsize=2,
            label=r"$V_{\mathrm{out}}/V_{\mathrm{in}}$")
fx = np.linspace(x1.min(), fc_r1, 50)
ax.plot(fx / 1e3, line1[0] * fx + line1[1], "--", color="#2c6fbb", lw=1)
if have_gen:
    ax.errorbar(f[g] / 1e3, rg[g], yerr=drg[g], fmt="s", color="#c0392b", ms=4,
                capsize=2, label=r"$V_{\mathrm{out}}/V_{\mathrm{gen}}$")
    fx = np.linspace(x2.min(), fc_r2, 50)
    ax.plot(fx / 1e3, line2[0] * fx + line2[1], "--", color="#c0392b", lw=1)
ax.axvspan((fc_nom - dfc_nom) / 1e3, (fc_nom + dfc_nom) / 1e3, color="0.6",
           alpha=0.15, lw=0, label=r"Theory $f_c$ (nominal $L, C$) ±1σ")
ax.axvline(fc_fit / 1e3, color="0.2", ls=":", lw=1.2,
           label=rf"$f_c$ from dispersion fit = {fc_fit/1e3:.1f} kHz")
ax.axvline(fc_amp / 1e3, color="#c0392b", ls="--", lw=1,
           label=rf"$f_c$ from amplitude = {fc_amp/1e3:.1f} ± {dfc_amp/1e3:.1f} kHz")
ax.set_xlabel("Frequency $f$ (kHz)", fontsize=12)
ax.set_ylabel("Amplitude ratio", fontsize=12)
ax.set_title("Frequency response of the line", fontsize=13)
ax.set_xlim(0, max(fc_nom + dfc_nom, fc_fit) / 1e3 * 1.03)
ax.set_ylim(0, 1.05)
ax.grid(alpha=0.3)
ax.legend(fontsize=8.5, loc="lower left")
fig.tight_layout()
fig.savefig(out("task27d_amplitude_ratio.png"), dpi=170)
plt.close(fig)

# ============================================================== save tables
pd.DataFrame(dict(n=n, f_n=f, df_used=df_use, k_n=k, omega_n=w,
                  omega_fit=lumped_w(k, sq_fit), v_phase=vp, dv_phase=dvp,
                  ratio_in=ratio,
                  ratio_gen=pts.ratio_out_gen if "ratio_out_gen" in pts else np.nan)
             ).to_csv(out("task27_points.csv"), index=False)
pd.DataFrame(dict(k_mid=k_mid, f_mid=f_mid, v_group=vg_fd, dv_group=dvg_fd,
                  v_group_model=vg_model_mid)).to_csv(out("task27_group_velocity.csv"),
                                                      index=False)

print(f"\nSaved to {RUN_DIR}:")
for name in sorted(os.listdir(RUN_DIR)):
    print("  " + name)

sys.stdout = sys.__stdout__
_log.close()