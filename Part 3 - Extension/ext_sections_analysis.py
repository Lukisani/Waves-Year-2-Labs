"""
Extension - block-by-block map of the lumped transmission line.

Data: sine-wave captures with probe 1 (C1) fixed at node 0, probe 2 (C2) at
node m = 0, 4, 8, ..., 40, and C3 at the input BNC, at several frequencies.
File names: F<freq>-<node>.CSV  (a few variants such as EXT-F5-4, F516 are
also understood). The frequency is MEASURED from the data, not taken from the
file name.

Research questions
  RQ1  How large is the variation between sections of the line?
       -> fit a transfer-matrix model with its own L and C for each of the
          10 blocks of 4 sections, to all nodes and frequencies at once.
  RQ2  Does this non-uniform model describe the line significantly better
       than a uniform line?  -> chi^2 comparison + F-test, and a prediction
       test against the Task 2.6 input-impedance data (a separate dataset).

Analysis-method check (simulation): synthetic data from a known non-uniform
line, with the same frequencies and noise, is refitted to measure the bias and
scatter of the recovered block values.

Every run writes to a NEW folder <OUTPUT_DIR>/run_<date>_<time>/ and saves
everything printed to ext_results.txt.
"""
import os
import re
import sys
import glob
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from scipy import stats

# ============================================================== settings
BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "sections_data")                # the F*.CSV files
TASK26_POINTS = os.path.join(BASE, "task26_phase_points.csv")  # for the RQ2 test
OUTPUT_DIR = os.path.join(BASE, "ext_output")

EXCLUDE = ["F30-01.CSV"]        # truncated duplicate of F30-24 (no C3)
MIN_POINTS = 50_000             # files shorter than this are skipped

N_SEC = 40
BLOCK = 4                       # test hoops every 4 nodes -> 10 blocks
N_BLOCK = N_SEC // BLOCK
R_IN = 100.0                    # board resistor between BNC and node 0 (ohm)

SQRT_LC0 = 2.1141e-6            # from the Task 2.6/2.7 dispersion fit
Z0_0 = 150.0                    # starting guess for sqrt(L/C)

# Uncertainty floors (the repeat sweep at 115 kHz is used to set the rest)
SIG_PHASE_FLOOR = 0.005         # rad
SIG_LNAMP_FLOOR = 0.005         # fractional amplitude
SIG_LNZ = 0.02                  # input impedance (fractional / rad)
CAL_TOL = 0.005                 # rad: calibration further than this from the skew model is rejected

FIT_MAX_KHZ = None              # e.g. 35 -> fit only sweeps below 35 kHz (robustness check)
N_SYNTH = 20                    # synthetic recovery runs (simulation check)
SYNTH_SPREAD = 0.05             # block-to-block spread used for the synthetic lines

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


_log = open(os.path.join(RUN_DIR, "ext_results.txt"), "w", encoding="utf-8")
sys.stdout = Tee(sys.__stdout__, _log)
out = lambda name: os.path.join(RUN_DIR, name)
wrap = lambda x: np.angle(np.exp(1j * np.asarray(x)))
rng = np.random.default_rng(2026)

print("Extension: block-by-block map of the transmission line -",
      datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
print(f"Data folder:   {DATA_DIR}\nOutput folder: {RUN_DIR}\n")


# # ============================================================== 1. load + fit files
# def parse_name(name):
#     """(frequency label, node of probe 2) from the file name; handles variants
#     such as F5-4, EXT-F5-4 and F516 (= 5 kHz label, node 16)."""
#     s = re.sub(r"(?i)^EXT-", "", os.path.splitext(name)[0])
#     m = re.fullmatch(r"F(\d+)-(\d+)", s)
#     if m:
#         return m[1], int(m[2])
#     m = re.fullmatch(r"F(\d+)", s)
#     if m:
#         digits = m[1]
#         for cut in range(1, len(digits)):
#             node = int(digits[cut:])
#             if node % BLOCK == 0 and node <= N_SEC and (digits[cut] != "0" or digits[cut:] == "0"):
#                 return digits[:cut], node
#     return None, None


# def fit_phasors(t, cols):
#     """Shared-frequency sine fit; returns f and the complex phasor of each column."""
#     t = t - t.mean()
#     v = cols[0] - cols[0].mean()
#     dt = np.median(np.diff(t))
#     nfft = 8 * len(v)
#     spec = np.abs(np.fft.rfft(v * np.hanning(len(v)), nfft))
#     fr = np.fft.rfftfreq(nfft, dt)
#     k = np.argmax(spec[1:]) + 1
#     a, b, c = np.log(spec[k - 1:k + 2])
#     f = (k + 0.5 * (a - c) / (a - 2 * b + c)) * (fr[1] - fr[0])

#     def sse(ff):
#         M = np.column_stack([np.sin(2 * np.pi * ff * t), np.cos(2 * np.pi * ff * t), np.ones_like(t)])
#         return np.sum((M @ np.linalg.lstsq(M, cols[0], rcond=None)[0] - cols[0]) ** 2)
#     for span in (2e-3, 2e-4, 2e-5):              # refine frequency
#         grid = f * (1 + np.linspace(-span, span, 41))
#         f = grid[np.argmin([sse(g) for g in grid])]
#     M = np.column_stack([np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t), np.ones_like(t)])
#     ph = []
#     for v in cols:
#         a, b, _ = np.linalg.lstsq(M, v, rcond=None)[0]
#         ph.append(complex(a, b))
#     return f, ph


# rows = []
# for p in sorted(glob.glob(os.path.join(DATA_DIR, "*.CSV")) + glob.glob(os.path.join(DATA_DIR, "*.csv"))):
#     name = os.path.basename(p)
#     if name in EXCLUDE:
#         print(f"skipped {name} (in EXCLUDE list)")
#         continue
#     d = pd.read_csv(p)
#     if len(d) < MIN_POINTS or d.shape[1] < 4 or d.iloc[:, 3].isna().all():
#         print(f"skipped {name} (too short or no C3)")
#         continue
#     label, node = parse_name(name)
#     if node is None:
#         print(f"skipped {name} (could not read node number)")
#         continue
#     f, (P1, P2, P3) = fit_phasors(d.iloc[:, 0].to_numpy(float),
#                                   [d.iloc[:, i].to_numpy(float) for i in (1, 2, 3)])
#     I0 = (P3 - P1) / R_IN
#     rows.append(dict(file=name, label=label, node=node, f=f, P1=P1, P2=P2, P3=P3,
#                      H=P2 / P1, Zin=P1 / I0, emf=abs(P3 + 50 * I0)))
# files = pd.DataFrame(rows)

# # group into sweeps: same measured frequency (within 0.1 %) and same file-name prefix
# files["fname_freq"] = files.label
# files["f_round"] = (files.f / 10).round() * 10
# files["sweep"] = files.fname_freq + "@" + (files.f_round / 1e3).round(2).astype(str) + "kHz"
# print("\nSweeps found (file-name label -> measured frequency):")
# for s, g in files.groupby("sweep"):
#     label = g.fname_freq.iloc[0]
#     fk = g.f.mean() / 1e3
#     note = ""
#     try:
#         if abs(float(label) - fk) / fk > 0.05:
#             note = "   !! file name says %s kHz - generator was not changed" % label
#     except ValueError:
#         pass
#     print(f"  F{label:>4s} files: f = {fk:8.3f} kHz, nodes {sorted(g.node.tolist())}{note}")
# print(f"\nGenerator EMF over all files: {files.emf.mean():.3f} V "
#       f"(range {files.emf.min():.3f}-{files.emf.max():.3f} V)")

# # ============================================================== 2. calibration
# # Probe/channel mismatch: C2/C1 with both probes on node 0. A pure timing skew
# # between channels gives a phase offset proportional to frequency, so each
# # calibration is checked against phase = 2 pi f tau (tau fitted robustly).
# cal_rows = files[files.node == 0]
# fc_, pc_ = cal_rows.f.to_numpy(), np.angle(cal_rows.H.to_numpy())
# tau = np.median(pc_ / (2 * np.pi * fc_))
# gain = np.median(np.abs(cal_rows.H.to_numpy()))
# print(f"\nChannel calibration: gain C2/C1 = {gain:.4f}, timing skew tau = {tau*1e9:.2f} ns")
# cal = {}
# for s_, g in files.groupby("sweep"):
#     c = g[g.node == 0]
#     f0 = g.f.mean()
#     model = gain * np.exp(1j * 2 * np.pi * f0 * tau)
#     if len(c):
#         h = c.H.iloc[0]
#         dev = wrap(np.angle(h) - np.angle(model))
#         use = h if abs(dev) < CAL_TOL else model
#         flag = "" if abs(dev) < CAL_TOL else "  !! outlier - replaced by skew model"
#         print(f"  {s_:16s}: |C2/C1| = {abs(h):.4f}, phase {np.angle(h)*1e3:+6.2f} mrad "
#               f"(skew model {np.angle(model)*1e3:+5.2f}){flag}")
#     else:
#         use = model
#         print(f"  {s_:16s}: no node-0 file - using skew model")
#     cal[s_] = use
# files["Hc"] = [r.H / cal.get(r.sweep, 1) for r in files.itertuples()]
# data = files[files.node > 0].copy()
# if FIT_MAX_KHZ is not None:
#     data = data[data.f < FIT_MAX_KHZ * 1e3].copy()
#     files = files[files.f < FIT_MAX_KHZ * 1e3].copy()
#     print(f"\n!! Fitting only sweeps below {FIT_MAX_KHZ} kHz")

# # ============================================================== 3. model
# L0, C0 = SQRT_LC0 * Z0_0, SQRT_LC0 / Z0_0


# def line_response(f, Lb, Cb, RT, R0, R1):
#     """Node voltages V_m/V_0 (m = 0..40) and Z_in at node 0, for block values.
#     Lb, Cb: arrays of length N_BLOCK (each block = 4 identical sections).
#     Node capacitors: node j (1..39) belongs to block (j-1)//4; ends are C/2."""
#     w = 2 * np.pi * np.atleast_1d(f)[:, None]
#     L = np.repeat(Lb, BLOCK)
#     Cn = np.empty(N_SEC + 1)
#     Cn[1:N_SEC] = Cb[(np.arange(1, N_SEC) - 1) // BLOCK]
#     Cn[0], Cn[N_SEC] = Cb[0] / 2, Cb[-1] / 2
#     R = R0 + R1 * (np.atleast_1d(f)[:, None] / 1e5)
#     V = np.zeros((w.shape[0], N_SEC + 1), complex)
#     V[:, N_SEC] = 1.0
#     I = V[:, N_SEC] * (1 / RT + 1j * w[:, 0] * Cn[N_SEC])
#     for i in range(N_SEC, 0, -1):                 # walk back from the load
#         V[:, i - 1] = V[:, i] + I * (R[:, 0] + 1j * w[:, 0] * L[i - 1])
#         I = I + 1j * w[:, 0] * Cn[i - 1] * V[:, i - 1]
#     Zin = V[:, 0] / I
#     return V / V[:, [0]], Zin


# # ---- uncertainty model from the repeat sweep(s) at the same frequency
# def predicted_total_phase(f, m):
#     return 2 * np.arcsin(np.clip(f * np.pi * SQRT_LC0, 0, 1)) * m


# rep = []
# for (fr, node), g in data.groupby(["f_round", "node"]):
#     if len(g) >= 2:
#         h = g.Hc.to_numpy()
#         rep.append(dict(f=fr, node=node, dphi=abs(wrap(np.angle(h[0] / h[1]))),
#                         dlnA=abs(np.log(abs(h[0] / h[1]))),
#                         phi_tot=predicted_total_phase(fr, node)))
# rep = pd.DataFrame(rep)
# if len(rep):
#     # per-measurement scatter = difference / sqrt 2; phase drift grows with total phase
#     eps = np.sqrt(np.mean((rep.dphi / np.sqrt(2) / rep.phi_tot) ** 2))
#     sig_lnA = max(SIG_LNAMP_FLOOR, np.sqrt(np.mean((rep.dlnA / np.sqrt(2)) ** 2)))
#     print(f"\nRepeat sweep(s): {len(rep)} repeated (f, node) pairs")
#     print(f"  phase drift between sweeps ~ {eps*100:.3f} % of the accumulated phase "
#           f"(max difference {rep.dphi.max():.3f} rad)")
#     print(f"  amplitude scatter ~ {sig_lnA*100:.2f} %")
# else:
#     eps, sig_lnA = 0.002, 0.01
#     print("\nNo repeat sweeps - using default uncertainties")
# data["sig_phi"] = np.sqrt(SIG_PHASE_FLOOR ** 2 +
#                           (eps * predicted_total_phase(data.f, data.node)) ** 2)
# data["sig_lnA"] = sig_lnA

# sweeps = files.groupby("sweep").agg(f=("f", "mean"),
#                                     Zin=("Zin", lambda z: np.mean(np.asarray(z)))).reset_index()
# F = data.f.to_numpy()
# NODE = data.node.to_numpy()
# HM = data.Hc.to_numpy()
# SP, SA = data.sig_phi.to_numpy(), data.sig_lnA.to_numpy()
# FS, ZM = sweeps.f.to_numpy(), sweeps.Zin.to_numpy()


# def residuals(model_H, model_Z, HM=HM, ZM=ZM):
#     rH = np.log(HM / model_H)                     # ln-amplitude + i*phase difference
#     rZ = np.log(ZM / model_Z)
#     return np.concatenate([rH.real / SA, wrap(rH.imag) / SP,
#                            rZ.real / SIG_LNZ, wrap(rZ.imag) / SIG_LNZ])


# def unpack(x, kind):
#     if kind == "block":
#         Lb, Cb = L0 * np.exp(x[:N_BLOCK]), C0 * np.exp(x[N_BLOCK:2 * N_BLOCK])
#         RT, R0, R1 = x[2 * N_BLOCK:]
#     else:
#         Lb, Cb = np.full(N_BLOCK, L0 * np.exp(x[0])), np.full(N_BLOCK, C0 * np.exp(x[1]))
#         RT, R0, R1 = x[2:]
#     return Lb, Cb, RT, R0, R1


# def model_eval(x, kind, f_data=F, node=NODE, f_z=FS):
#     Lb, Cb, RT, R0, R1 = unpack(x, kind)
#     allf = np.concatenate([f_data, f_z])
#     V, Z = line_response(allf, Lb, Cb, RT, R0, R1)
#     H = V[np.arange(len(f_data)), node]
#     return H, Z[len(f_data):]


# def fit(kind, HM=HM, ZM=ZM, x0=None):
#     if x0 is None:
#         x0 = (np.concatenate([np.zeros(2 * N_BLOCK), [150, 0.5, 2.0]]) if kind == "block"
#               else np.array([0, 0, 150, 0.5, 2.0]))
#     nb = 2 * N_BLOCK if kind == "block" else 2
#     lo = np.concatenate([np.full(nb, -0.5), [20, 0, -5]])
#     hi = np.concatenate([np.full(nb, 0.5), [2000, 20, 50]])
#     fun = lambda x: residuals(*model_eval(x, kind), HM=HM, ZM=ZM)
#     sol = least_squares(fun, x0, bounds=(lo, hi), x_scale="jac", max_nfev=4000)
#     J = sol.jac
#     chi2 = np.sum(sol.fun ** 2)
#     dof = len(sol.fun) - len(sol.x)
#     cov = np.linalg.pinv(J.T @ J)
#     return sol.x, cov, chi2, dof


# # ============================================================== 4. fits
# print("\nFITS (data: complex V_m/V_0 at every node and frequency + Z_in per sweep)")
# xu, covu, chi2u, dofu = fit("uniform")
# xb, covb, chi2b, dofb = fit("block")
# for lab, x, chi2, dof in (("Uniform line", xu, chi2u, dofu), ("Block model ", xb, chi2b, dofb)):
#     Lb, Cb, RT, R0, R1 = unpack(x, "block" if "Block" in lab else "uniform")
#     print(f"  {lab}: chi^2 = {chi2:9.1f}, dof = {dof:3d}, reduced = {chi2/dof:7.2f} | "
#           f"R_T = {RT:6.1f} ohm, loss R = {R0:.2f} + {R1:.2f} (f/100 kHz) ohm/inductor")

# Fstat = ((chi2u - chi2b) / (dofu - dofb)) / (chi2b / dofb)
# p_F = stats.f.sf(Fstat, dofu - dofb, dofb)
# print(f"\nRQ2  F-test, block vs uniform: F = {Fstat:.1f} on ({dofu-dofb}, {dofb}) dof, "
#       f"p = {p_F:.2e}  -> "
#       + ("the block model is a significantly better description" if p_F < 0.05
#          else "no significant improvement"))

# # block values, uncertainties scaled by sqrt(reduced chi^2) if > 1
# scale = np.sqrt(max(1.0, chi2b / dofb))
# err = np.sqrt(np.diag(covb)) * scale
# Lb, Cb, RT, R0, R1 = unpack(xb, "block")
# sq = np.sqrt(Lb * Cb)
# z0 = np.sqrt(Lb / Cb)
# dlnL, dlnC = err[:N_BLOCK], err[N_BLOCK:2 * N_BLOCK]
# cLC = np.array([covb[i, N_BLOCK + i] for i in range(N_BLOCK)]) * scale ** 2
# dln_sq = 0.5 * np.sqrt(dlnL ** 2 + dlnC ** 2 + 2 * cLC)
# dln_z0 = 0.5 * np.sqrt(dlnL ** 2 + dlnC ** 2 - 2 * cLC)

# print("\nRQ1  BLOCK-BY-BLOCK VALUES (each block = 4 sections; errors scaled by "
#       f"sqrt(chi2_red) = {scale:.2f})")
# print("  block  nodes    L (µH)        C (nF)       sqrt(LC) (µs)       sqrt(L/C) (ohm)")
# for b in range(N_BLOCK):
#     print(f"   {b+1:2d}   {4*b:2d}-{4*b+4:2d}  {Lb[b]*1e6:6.1f} ± {Lb[b]*dlnL[b]*1e6:4.1f}  "
#           f"{Cb[b]*1e9:5.2f} ± {Cb[b]*dlnC[b]*1e9:4.2f}  "
#           f"{sq[b]*1e6:6.4f} ± {sq[b]*dln_sq[b]*1e6:6.4f}   {z0[b]:6.1f} ± {z0[b]*dln_z0[b]:4.1f}")


# def spread_with_error(vals, rel_err):
#     """Block-to-block spread (std of ln values), with the part expected from the
#     measurement errors removed, and a bootstrap uncertainty."""
#     lv = np.log(vals)
#     obs = np.std(lv, ddof=1)
#     noise = np.sqrt(np.mean(rel_err ** 2))
#     intrinsic = np.sqrt(max(obs ** 2 - noise ** 2, 0))
#     boots = []
#     for _ in range(2000):
#         s = rng.choice(lv, len(lv))
#         boots.append(np.sqrt(max(np.std(s, ddof=1) ** 2 - noise ** 2, 0)))
#     return obs, noise, intrinsic, np.std(boots)


# print("\n  Block-to-block spread (std of ln value):")
# spreads = {}
# for lab, v, e in (("sqrt(LC)", sq, dln_sq), ("sqrt(L/C)", z0, dln_z0),
#                   ("L", Lb, dlnL), ("C", Cb, dlnC)):
#     obs, noise, intr, dintr = spread_with_error(v, e)
#     spreads[lab] = (intr, dintr)
#     print(f"    {lab:9s}: observed {obs*100:5.2f} %, expected from errors {noise*100:5.2f} %, "
#           f"intrinsic {intr*100:5.2f} ± {dintr*100:4.2f} %"
#           f"  -> per component ~ {intr*np.sqrt(BLOCK)*100:4.1f} % (x sqrt 4 for 4-section average)")

# # ============================================================== 5. simulation check
# print(f"\nSIMULATION CHECK: refit {N_SYNTH} synthetic lines "
#       f"(block spread {SYNTH_SPREAD*100:.0f} %, same frequencies, nodes and noise)")
# rec_err, rec_spread, true_spread = [], [], []
# for s in range(N_SYNTH):
#     xt = np.concatenate([rng.normal(0, SYNTH_SPREAD, 2 * N_BLOCK), [RT, R0, R1]])
#     Ht, Zt = model_eval(xt, "block")
#     Hn = Ht * np.exp(rng.normal(0, SA) + 1j * rng.normal(0, SP))
#     Zn = Zt * np.exp(rng.normal(0, SIG_LNZ, len(Zt)) + 1j * rng.normal(0, SIG_LNZ, len(Zt)))
#     xf, _, _, _ = fit("block", HM=Hn, ZM=Zn)
#     sq_t = 0.5 * (xt[:N_BLOCK] + xt[N_BLOCK:2 * N_BLOCK])
#     sq_f = 0.5 * (xf[:N_BLOCK] + xf[N_BLOCK:2 * N_BLOCK])
#     rec_err.append(sq_f - sq_t)
#     true_spread.append(np.std(sq_t, ddof=1))
#     rec_spread.append(np.std(sq_f, ddof=1))
# rec_err = np.array(rec_err)
# print(f"  sqrt(LC) per block: bias {rec_err.mean()*100:+.3f} %, "
#       f"rms recovery error {np.sqrt(np.mean(rec_err**2))*100:.3f} %")
# print(f"  spread: true {np.mean(true_spread)*100:.2f} %, recovered {np.mean(rec_spread)*100:.2f} % "
#       f"(bias {np.mean(np.array(rec_spread)-np.array(true_spread))*100:+.2f} %)")

# ============================================================== 6. prediction test (Task 2.6 Z_in)
if os.path.exists(TASK26_POINTS):
    t26 = pd.read_csv(TASK26_POINTS).dropna(subset=["Zin_ohm"])
    t26 = t26[t26.parity_ok.astype(bool)]
    Zm = t26.Zin_ohm.to_numpy() * np.exp(1j * np.radians(t26.Zin_deg.to_numpy()))
    f26 = t26.f_n.to_numpy()
#     preds = {}
#     _, preds["ideal (uniform, lossless)"] = line_response(f26, np.full(N_BLOCK, L0),
#                                                           np.full(N_BLOCK, C0), RT, 0, 0)
#     _, preds["uniform fit"] = line_response(f26, *unpack(xu, "uniform"))
#     _, preds["block fit"] = line_response(f26, *unpack(xb, "block"))
#     print("\nRQ2  PREDICTION TEST on the Task 2.6 Z_in data (not used in the fit):")
#     lnZ = np.log(Zm / 150)
#     for k, zp in preds.items():
#         d = np.log(Zm / zp)
#         corr = (np.corrcoef(np.abs(lnZ), np.abs(np.log(zp / 150)))[0, 1]
#                 if np.std(np.log(np.abs(zp))) > 0.01 else np.nan)
#         print(f"  {k:26s}: rms |ln(Z_meas/Z_model)| = {np.sqrt(np.mean(np.abs(d)**2)):.3f}, "
#               f"correlation of |ln(Z/150)| = {corr:+.2f}")
#     print("  (Block values resolve 4-section averages only, so only the part of the Z_in")
#     print("   pattern caused by block-scale variation can be reproduced.)")
# else:
#     t26, preds = None, {}

# ============================================================== 7. plots
# sw = sorted(data.sweep.unique(), key=lambda s: data[data.sweep == s].f.mean())
# cols = plt.cm.viridis(np.linspace(0, 0.9, len(sw)))

# # (a) phase deviation from a uniform line, per node
# fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.8))
# mm = np.arange(0, N_SEC + 1)
# for s, c in zip(sw, cols):
#     g = data[data.sweep == s].sort_values("node")
#     f0 = g.f.mean()
#     Vb, _ = line_response(np.array([f0]), Lb, Cb, RT, R0, R1)
#     Vu, _ = line_response(np.array([f0]), *unpack(xu, "uniform"))
#     ref = np.unwrap(np.angle(Vu[0]))
#     phm = ref[g.node] + wrap(np.angle(g.Hc.to_numpy()) - ref[g.node])
#     ax[0].errorbar(g.node, (phm - ref[g.node]) * 1e3, yerr=g.sig_phi * 1e3, fmt="o",
#                    color=c, ms=4, capsize=2, label=f"{f0/1e3:.1f} kHz ({s.split('@')[0]})")
#     ax[0].plot(mm, (np.unwrap(np.angle(Vb[0])) - ref) * 1e3, "-", color=c, lw=1)
#     ax[1].errorbar(g.node, np.abs(g.Hc), yerr=np.abs(g.Hc) * g.sig_lnA, fmt="o", color=c,
#                    ms=4, capsize=2)
#     ax[1].plot(mm, np.abs(Vb[0]), "-", color=c, lw=1)
#     ax[1].plot(mm, np.abs(Vu[0]), ":", color=c, lw=1)
# ax[0].axhline(0, color="0.5", lw=0.8)
# ax[0].set_xlabel("Node")
# ax[0].set_ylabel("Phase lag minus uniform-line fit (mrad)")
# ax[0].set_title("Phase along the line: points = data, lines = block model")
# ax[0].legend(fontsize=7.5)
# ax[0].grid(alpha=0.3)
# ax[1].set_xlabel("Node")
# ax[1].set_ylabel(r"$|V_m/V_0|$")
# ax[1].set_title("Amplitude along the line (solid: block model, dotted: uniform)")
# ax[1].grid(alpha=0.3)
# fig.tight_layout()
# fig.savefig(out("ext_node_map.png"), dpi=160)
# plt.close(fig)

# # (b) block values
# fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
# b = np.arange(1, N_BLOCK + 1)
# ax[0].errorbar(b, (sq / np.mean(sq) - 1) * 100, yerr=dln_sq * 100, fmt="o", capsize=3,
#                color="#2c6fbb")
# ax[0].axhline(0, color="0.5", lw=0.8)
# ax[0].set_xlabel("Block (4 sections each; block 1 = nodes 0-4)")
# ax[0].set_ylabel(r"$\sqrt{LC}$ deviation from mean (%)")
# ax[0].set_title(r"Delay per section, block by block")
# ax[0].grid(alpha=0.3)
# ax[0].set_xticks(b)
# ax[1].errorbar(b, z0, yerr=z0 * dln_z0, fmt="s", capsize=3, color="#c0392b")
# ax[1].axhline(np.mean(z0), color="0.5", lw=0.8)
# ax[1].set_xlabel("Block")
# ax[1].set_ylabel(r"$\sqrt{L/C}$ ($\Omega$)")
# ax[1].set_title("Characteristic impedance, block by block")
# ax[1].grid(alpha=0.3)
# ax[1].set_xticks(b)
# fig.tight_layout()
# fig.savefig(out("ext_block_values.png"), dpi=160)
# plt.close(fig)

# # (c) prediction test
# if t26 is not None:
#     fig, ax = plt.subplots(figsize=(7.5, 4.6))
#     ax.plot(t26.f_n / 1e3, np.abs(Zm), "ko-", ms=5, lw=1, label="Measured (Task 2.6)", zorder=5)
#     for (k, zp), c, mk in zip(preds.items(), ("0.6", "#2c6fbb", "#c0392b"), ("--", "-.", "-")):
#         ax.plot(t26.f_n / 1e3, np.abs(zp), mk, color=c, lw=1.4, label=f"Prediction: {k}")
#     ax.set_yscale("log")
#     ax.set_xlabel("Phase-point frequency (kHz)")
#     ax.set_ylabel(r"$|Z_\mathrm{in}|$ ($\Omega$)")
#     ax.set_title(r"Predicting the Task 2.6 $Z_\mathrm{in}$ from the node-map fit")
#     ax.grid(alpha=0.3, which="both")
#     ax.legend(fontsize=8.5)
#     fig.tight_layout()
#     fig.savefig(out("ext_zin_prediction.png"), dpi=160)
#     plt.close(fig)

# ---- uncertainties on Z_in: half the spread between the two bound files (+ channel-mismatch floor)
R_IN, G_MISMATCH = 99.6, 0.003          # G_MISMATCH: assumed C1-C3 gain mismatch (not measured)
ff = pd.read_csv(os.path.join(BASE, "task26_file_fits.csv")).dropna(subset=["Zin_ohm"])
spread = (ff.groupby("n").Zin_ohm
            .agg(lambda z: 0.5 * (z.max() - z.min()) if len(z) == 2 else np.nan))
dZ_bounds = t26.n.map(spread).to_numpy()          # NaN where only one bound has C3
absZ = np.abs(Zm)
dZ_chan = G_MISMATCH * (1 + absZ / R_IN) * absZ   # mismatch amplified by (1 + Z/R_IN)
dZ = np.sqrt(np.nan_to_num(dZ_bounds) ** 2 + dZ_chan ** 2)

# plot with the input impedance swings, error bars and the ideal-line expectation
RT_26, dRT_26 = 176.4, 16.8   # Task 2.6 termination, fitted in reflection_testing.py

if t26 is not None:
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.errorbar(t26.f_n / 1e3, absZ, xerr=t26.df_n / 1e3, yerr=dZ, fmt="ko-", ms=4, lw=1,
                elinewidth=1, capsize=2.5, label="Measured", zorder=5)
    ax.axhspan(RT_26 - dRT_26, RT_26 + dRT_26, color="#c0392b", alpha=0.15, lw=0)
    ax.axhline(RT_26, color="#c0392b", ls="--", lw=1.6,
               label=rf"Ideal line: $Z_\mathrm{{in}} = R_T = {RT_26:.0f} \pm {dRT_26:.0f}\ \Omega$")
    ax.set_yscale("log")
    ax.set_xlabel("Phase-point frequency (kHz)", fontsize=12)
    ax.set_ylabel(r"$|Z_\mathrm{in}|$ ($\Omega$)", fontsize=15)
    ax.set_title(r"Input Impedance against Frequency at phase points", fontsize=12)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out("impedance swings.png"), dpi=160)
    plt.close(fig)


# # tables
# pd.DataFrame(dict(block=b, nodes=[f"{4*i}-{4*i+4}" for i in range(N_BLOCK)],
#                   L_uH=Lb * 1e6, dL_uH=Lb * dlnL * 1e6, C_nF=Cb * 1e9, dC_nF=Cb * dlnC * 1e9,
#                   sqrtLC_us=sq * 1e6, dsqrtLC_us=sq * dln_sq * 1e6,
#                   Z0_ohm=z0, dZ0_ohm=z0 * dln_z0)).to_csv(out("ext_block_values.csv"), index=False)
# files.assign(H_amp=np.abs(files.Hc), H_phase=np.angle(files.Hc),
#              Zin_ohm=np.abs(files.Zin), Zin_deg=np.degrees(np.angle(files.Zin))) \
#     .drop(columns=["P1", "P2", "P3", "H", "Hc", "Zin"]).to_csv(out("ext_file_fits.csv"), index=False)

# print(f"\nSaved to {RUN_DIR}:")
# for nm in sorted(os.listdir(RUN_DIR)):
#     print("  " + nm)
# sys.stdout = sys.__stdout__
# _log.close()