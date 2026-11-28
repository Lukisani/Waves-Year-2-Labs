"""
Task 2.5 - Speed of propagation of pulses along the lumped transmission line.

(a) Measured speed: fit time delay vs node number with a straight line,
        t = n / v + t0
    The slope is 1/v (seconds per section). Also compute v over several
    separate intervals of the line as a cross-check on the uncertainty.
(b) Theoretical phase velocity v = 1/sqrt(LC) from the manufacturer's values,
    with uncertainty propagated from the component tolerances.
    Then test whether the two values are compatible.

Usage:  python task2_5_propagation_speed.py propagation_speed_data.csv
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from logs import start_log, stop_log, _Tee
import os

output_dir = 'Task 2.5/Task 2.5 data_output'
start_log(os.path.join(output_dir, 'results.txt'))   # everything printed below is also written to results.txt

# ---------------------------------------------------------------- settings
CSV_FILE = "Task 2.5/Task 2.5 data_input/propagation_speed_data.csv"

SIGMA_T_US = 5

# Manufacturer's values (per section) and fractional tolerances
L, dL_frac = 330e-6, 0.20   # H/section, ±20 %
C, dC_frac = 15e-9, 0.10    # F/section, ±10 %

# ---------------------------------------------------------------- load data
data = np.loadtxt(CSV_FILE, delimiter=",", skiprows=1)
n = data[:, 0]               # node number of probe 2 (probe 1 at node 0)
t = data[:, 1] * 1e-6        # delay in seconds

# ---------------------------------------------------------------- (a) fit
def line(n, a, b):
    return a * n + b         # a = seconds per section, b = offset

if SIGMA_T_US is None:
    popt, pcov = curve_fit(line, n, t)                 # errors scaled by residuals
else:
    sig = np.full_like(t, SIGMA_T_US * 1e-6)
    popt, pcov = curve_fit(line, n, t, sigma=sig, absolute_sigma=True)

a, b = popt
da, db = np.sqrt(np.diag(pcov))

v_meas = 1 / a
dv_meas = da / a**2          # propagate: v = 1/a  ->  dv = da / a^2

resid = t - line(n, *popt)
dof = len(n) - 2
chi2_red = None
if SIGMA_T_US is not None:
    chi2_red = np.sum((resid / (SIGMA_T_US * 1e-6))**2) / dof

# Cross-check: speed over separate, non-overlapping intervals of the line
n_full = np.concatenate(([0], n))
t_full = np.concatenate(([0], t))
v_int = np.diff(n_full) / np.diff(t_full)
v_int_mean = v_int.mean()
v_int_sem = v_int.std(ddof=1) / np.sqrt(len(v_int))

# ---------------------------------------------------------------- (b) theory
v_th = 1 / np.sqrt(L * C)
dv_th_frac = 0.5 * np.hypot(dL_frac, dC_frac)       # v ∝ (LC)^(-1/2)
dv_th = v_th * dv_th_frac

# ---------------------------------------------------------------- compatibility
t_stat = abs(v_meas - v_th) / np.hypot(dv_meas, dv_th)

# ---------------------------------------------------------------- report
print("=== Task 2.5(a): measured speed (straight-line fit) ===")
print(f"slope      = {a*1e6:.4f} ± {da*1e6:.4f} µs/section")
print(f"intercept  = {b*1e6:.2f} ± {db*1e6:.2f} µs")
print(f"v_meas     = ({v_meas/1e5:.3f} ± {dv_meas/1e5:.3f}) x 10^5 sections/s")
if chi2_red is not None:
    print(f"reduced chi^2 = {chi2_red:.2f}  (dof = {dof})")
print(f"RMS residual  = {np.sqrt(np.mean(resid**2))*1e6:.2f} µs")
print()
print("Cross-check: speed over each 4-node interval")
for (n0, n1), v in zip(zip(n_full[:-1], n_full[1:]), v_int):
    print(f"  nodes {int(n0):2d}-{int(n1):2d}: v = {v/1e5:.3f} x 10^5 sections/s")
print(f"  mean = ({v_int_mean/1e5:.3f} ± {v_int_sem/1e5:.3f}) x 10^5 sections/s "
      f"(spread = {v_int.std(ddof=1)/1e5:.3f})")
print()
print("=== Task 2.5(b): theoretical phase velocity ===")
print(f"v_th = 1/sqrt(LC) = ({v_th/1e5:.3f} ± {dv_th/1e5:.3f}) x 10^5 sections/s "
      f"(±{dv_th_frac*100:.1f} %)")
print()
print("=== Compatibility ===")
print(f"|v_meas - v_th| / sqrt(dv_meas^2 + dv_th^2) = {t_stat:.2f} sigma  ->  "
      + ("compatible" if t_stat < 2 else "NOT compatible at 2 sigma"))

# ---------------------------------------------------------------- plot
fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(7, 6.5), sharex=True,
    gridspec_kw={"height_ratios": [3, 1], "hspace": 0.06})

nn = np.linspace(0, 42, 200)
yerr = None if SIGMA_T_US is None else SIGMA_T_US
ax1.errorbar(n, t * 1e6, yerr=yerr, fmt="o", color="#2c6fbb", ms=6,
             capsize=3, label="Measured delay", zorder=3)
ax1.plot(nn, line(nn, *popt) * 1e6, "-", color="#c0392b", lw=1.6,
         label=rf"Fit: $v = ({v_meas/1e5:.2f} \pm {dv_meas/1e5:.2f})\times10^5$ sections/s")
ax1.plot(nn, nn / v_th * 1e6, "--", color="0.45", lw=1.3,
         label=rf"Theory $1/\sqrt{{LC}} = ({v_th/1e5:.2f} \pm {dv_th/1e5:.2f})\times10^5$ sections/s")
ax1.fill_between(nn, nn / (v_th + dv_th) * 1e6, nn / (v_th - dv_th) * 1e6,
                 color="0.6", alpha=0.18, lw=0)
ax1.set_ylabel(r"Time delay ($\mu$s)", fontsize=12)
ax1.set_title("Pulse propagation along the lumped transmission line", fontsize=13)
ax1.legend(fontsize=9, loc="upper left")
ax1.grid(alpha=0.3)
ax1.set_xlim(0, 42)
ax1.set_ylim(0, None)

ax2.axhline(0, color="#c0392b", lw=1)
ax2.errorbar(n, resid * 1e6, yerr=yerr, fmt="o", color="#2c6fbb", ms=5, capsize=3)
ax2.set_xlabel("Node number of probe 2 (sections from input)", fontsize=12)
ax2.set_ylabel(r"Residual ($\mu$s)", fontsize=11)
ax2.grid(alpha=0.3)

fig.savefig("Task 2.5/Task 2.5 data_output/task2_5_propagation_speed.png", dpi=170, bbox_inches="tight")

stop_log()

print("\nSaved plot to task2_5_propagation_speed.png")