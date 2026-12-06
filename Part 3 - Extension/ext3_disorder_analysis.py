"""
Extension, final analysis - three independent estimates of the component disorder,
and whether one disorder level explains everything.

Disorder level t: components spread uniformly within t x the rated tolerance
(L +-20 t %, C +-10 t %); t = 1 is the full rating. Spread in sqrt(LC) per component
= 0.5 sqrt((0.20 t)^2 + (0.10 t)^2) / sqrt(3) = 6.45 t %.

  1  NODE MAP (RQ1)  Fit a 10-block transfer-matrix model (own L, C per 4 sections) to
     the properly sampled node maps (< 45 kHz) with the MEASURED loss fixed. The
     measured block-to-block spread of sqrt(LC) is converted into t by simulation:
     synthetic node maps from random-component lines (same frequencies, nodes, noise)
     are fitted in exactly the same way.
  2  DISPERSION SCATTER (RQ2)  rms scatter of the Task 2.6 phase-point frequencies about
     f_c sin(n pi / 80), compared with random-component lines (same loss, R_T, Z0),
     including the visual-bound measurement noise.
  3  Z_IN SWINGS (RQ3)  S values from reflection_testing.py (entered below).
  4  TERMINATION TEST  The part of Z_in not explained by a uniform lossy line,
     ln(Z_meas / Z_uniform), for the three terminations: if the swings come from inside
     the line, the pattern should be the same for all terminations where the far end is
     not seen (high frequency).
  5  Comparison of all t estimates (weighted mean, chi^2 consistency).

Inputs (folders/files next to this script):
  sections_data/  low-frequency_node_map_data/  task26_phase_points.csv
  matched_termination_control_data/  Termination=75_data/  Termination=300_data/
Outputs: ext3_output/run_<date>_<time>/  ext3_results.txt + plots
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
from scipy.optimize import least_squares, curve_fit
from scipy import stats

# ============================================================== settings
BASE = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE, "ext3_output")
NODE_DIRS = {"sections_data": "s2", "low-frequency_node_map_data": "s3"}   # folder -> session
EXCLUDE = ["F30-01.CSV", "L30-12.CSV", "L10-16.CSV"]
NODEMAP_FMAX = 45e3            # hoop spacing samples the standing waves properly below ~40 kHz
SPLIT_RT = {("s3", 20): 20}    # sweep (session, kHz) whose R_T changed from this node on
TERM_DIRS = {"matched_termination_control_data": 142.8,
             "Termination=75_data": 70.6, "Termination=300_data": 299.8}
TASK26 = os.path.join(BASE, "task26_phase_points.csv")

N, BLOCK = 40, 4
NB = N // BLOCK
SQ = 2.1141e-6                 # sqrt(LC) from the dispersion fit
Z0 = 126.1                     # from reflection_testing.py (three terminations)
R_IN, LEAD = 99.6, 0.03
RT_S3 = 142.8 - LEAD           # session-3 matched termination (measured)
RT_26 = 176.4                  # Task 2.6 termination (fitted in reflection_testing.py)
R_DC = (20.0 - LEAD) / N
LOSS_A, LOSS_B = 0.928, 1.82   # measured loss, ext2_loss_analysis.py (skin + eddy)
loss = lambda f: R_DC + LOSS_A * np.sqrt(f / 1e5) + LOSS_B * (f / 1e5) ** 2

# measurement uncertainties (repeat sweeps / re-clip repeats)
SIG_PH0, DRIFT, SIG_LNA, SIG_LNZ = 0.005, 0.0014, 0.007, 0.02
CAL_TOL = 0.005                # rad; calibration further than this from the skew model is replaced

# Z_in-swing results from reflection_testing.py: label -> (best t, 16 % t, 84 % t)
ZIN_T = {"Z_in swings, Task 2.6": (0.61, 0.51, 0.73),
         "Z_in swings, session 3": (0.57, 0.46, 0.72)}

T_GRID = [0.25, 0.5, 0.75, 1.0, 1.25]
N_SYN_BLOCK = int(os.environ.get("N_SYN_BLOCK", 25))              # synthetic node maps per t (block-fit calibration)
N_SYN_DISP = 200               # synthetic lines per t (dispersion scatter)
F_GRID = np.linspace(1e3, 147e3, 6000)
rng = np.random.default_rng(7)
SIG_PER_T = 0.5 * np.hypot(0.20, 0.10) / np.sqrt(3)   # sqrt(LC) spread per component at t = 1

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


_log = open(os.path.join(RUN_DIR, "ext3_results.txt"), "w", encoding="utf-8")
sys.stdout = Tee(sys.__stdout__, _log)
out = lambda name: os.path.join(RUN_DIR, name)
wrap = lambda x: np.angle(np.exp(1j * np.asarray(x)))
print("Extension final analysis: disorder estimates -", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
print(f"Fixed: sqrt(LC) = {SQ*1e6:.4f} us, Z0 = {Z0} ohm, loss R = {R_DC:.3f} + {LOSS_A} sqrt(f/100k) "
      f"+ {LOSS_B} (f/100k)^2 ohm")


# ============================================================== shared tools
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


def line_nodes(f, L, Cn, RT):
    """V_m/V_0 for m = 0..40 and Z_in at node 0 (walk back from the load)."""
    f = np.atleast_1d(np.asarray(f, float))
    w = 2 * np.pi * f
    R = loss(f)
    V = np.zeros((len(f), N + 1), complex)
    V[:, N] = 1
    I = V[:, N] * (1 / RT + 1j * w * Cn[N])
    for i in range(N, 0, -1):
        V[:, i - 1] = V[:, i] + I * (R + 1j * w * L[i - 1])
        I = I + 1j * w * Cn[i - 1] * V[:, i - 1]
    return V / V[:, [0]], V[:, 0] / I


def blocks_to_line(Lb, Cb):
    L = np.repeat(Lb, BLOCK)
    Cn = np.empty(N + 1)
    Cn[1:N] = Cb[(np.arange(1, N) - 1) // BLOCK]
    Cn[0], Cn[N] = Cb[0] / 2, Cb[-1] / 2
    return L, Cn


def random_line(t):
    """Component-level disorder: 40 inductors, 43 capacitors (two in series at each end)."""
    L = SQ * Z0 * (1 + rng.uniform(-0.20 * t, 0.20 * t, N))
    Cf = SQ / Z0 * (1 + rng.uniform(-0.10 * t, 0.10 * t, N + 3))
    Cn = np.empty(N + 1)
    Cn[0] = 1 / (1 / Cf[0] + 1 / Cf[1])
    Cn[1:N] = Cf[2:N + 1]
    Cn[N] = 1 / (1 / Cf[N + 1] + 1 / Cf[N + 2])
    return L, Cn


# ============================================================== 1. node map
print("\n1. NODE MAP (block model, measured loss fixed)")
rows = []
for folder, sess in NODE_DIRS.items():
    for p in sorted(glob.glob(os.path.join(BASE, folder, "*.CSV"))):
        name = os.path.basename(p)
        m = re.match(r"[FL](\d+)-(\d+)\.CSV", name, re.I)
        if name in EXCLUDE or not m or int(m[2]) % BLOCK or int(m[2]) > N:
            continue
        f, (P1, P2, P3) = fit_phasors(p)
        rows.append(dict(file=name, sess=sess, label=int(m[1]), node=int(m[2]), f=f,
                         H=P2 / P1, Zin=P1 / ((P3 - P1) / R_IN)))
nm = pd.DataFrame(rows)
nm["sweep"] = nm.sess + "_" + nm.label.astype(str) + "_" + (nm.f / 1e3).round(1).astype(str)
print(f"  {len(nm)} files fitted (all frequencies, used for the channel calibration)")

# calibration per session: gain + timing skew; per-sweep node-0 file if consistent
for sess, g in nm[nm.node == 0].groupby("sess"):
    gain = np.median(np.abs(g.H))
    tau = np.median(np.angle(g.H) / (2 * np.pi * g.f))
    for _, r in nm[nm.sess == sess].groupby("sweep"):
        model = gain * np.exp(1j * 2 * np.pi * r.f.mean() * tau)
        c = r[r.node == 0]
        use = model
        if len(c) and abs(wrap(np.angle(c.H.iloc[0]) - np.angle(model))) < CAL_TOL:
            use = c.H.iloc[0]
        nm.loc[r.index, "cal"] = use
    print(f"  calibration {sess} (from {len(g)} node-0 files): gain {gain:.4f}, skew {tau*1e9:.2f} ns")
nm["Hc"] = nm.H / nm.cal
nm = nm[nm.f < NODEMAP_FMAX].reset_index(drop=True)          # keep properly sampled sweeps
print(f"  using {len(nm)} files below {NODEMAP_FMAX/1e3:.0f} kHz: " + ", ".join(
    f"{s} ({g.f.mean()/1e3:.2f} kHz)" for s, g in nm.groupby("sweep")))
nm["rtkey"] = [("b" if (s, l) in SPLIT_RT and n >= SPLIT_RT[(s, l)] else "a") + s
               for s, l, n in zip(nm.sess, nm.label, nm.node)]
dat = nm[nm.node > 0].reset_index(drop=True)
ph_tot = 2 * np.arcsin(np.clip(np.pi * dat.f * SQ, 0, 1)) * dat.node
SPH = np.sqrt(SIG_PH0 ** 2 + (DRIFT * ph_tot) ** 2).to_numpy()
sweeps = nm.groupby("sweep").agg(f=("f", "mean"), Z=("Zin", lambda z: np.mean(np.asarray(z))),
                                 key=("rtkey", "first")).reset_index()
RTKEYS = sorted(nm.rtkey.unique())          # 'as2', 'as3', 'bs3'
RT_FIXED = {"as3": RT_S3}                   # measured; others fitted
RT_FREE = [k for k in RTKEYS if k not in RT_FIXED]
print(f"  R_T: session 3 fixed at {RT_S3:.2f} ohm; fitted: {RT_FREE}")


def model_data(Lb, Cb, rts, d=dat, sw=sweeps):
    L, Cn = blocks_to_line(Lb, Cb)
    H = np.empty(len(d), complex)
    for key, g in d.groupby("rtkey"):
        for fval, gg in g.groupby("f"):
            V, _ = line_nodes([fval], L, Cn, rts[key])
            H[gg.index] = V[0, gg.node.to_numpy()]
    Z = np.array([line_nodes([r.f], L, Cn, rts[r.key])[1][0] for r in sw.itertuples()])
    return H, Z


def resid(x, kind, Hm, Zm, d=dat, sw=sweeps):
    if kind == "block":
        Lb, Cb = SQ * Z0 * np.exp(x[:NB]), SQ / Z0 * np.exp(x[NB:2 * NB])
        extra = x[2 * NB:]
    else:
        Lb, Cb = np.full(NB, SQ * Z0 * np.exp(x[0])), np.full(NB, SQ / Z0 * np.exp(x[1]))
        extra = x[2:]
    rts = dict(RT_FIXED)
    rts.update({k: v for k, v in zip(RT_FREE, extra)})
    H, Z = model_data(Lb, Cb, rts, d, sw)
    rH, rZ = np.log(Hm / H), np.log(Zm / Z)
    return np.concatenate([rH.real / SIG_LNA, wrap(rH.imag) / SPH, rZ.real / SIG_LNZ, wrap(rZ.imag) / SIG_LNZ])


def fit(kind, Hm, Zm):
    nb = 2 * NB if kind == "block" else 2
    x0 = np.concatenate([np.zeros(nb), np.full(len(RT_FREE), 150.0)])
    lo = np.concatenate([np.full(nb, -0.5), np.full(len(RT_FREE), 20.0)])
    hi = np.concatenate([np.full(nb, 0.5), np.full(len(RT_FREE), 2000.0)])
    s = least_squares(resid, x0, args=(kind, Hm, Zm), bounds=(lo, hi), x_scale="jac", max_nfev=3000)
    chi2, dof = np.sum(s.fun ** 2), len(s.fun) - len(s.x)
    return s.x, np.linalg.pinv(s.jac.T @ s.jac), chi2, dof


def block_spread(x, cov):
    """Observed block-to-block std of ln sqrt(LC), and the part expected from the fit errors."""
    lsq = 0.5 * (x[:NB] + x[NB:2 * NB])
    var = np.array([0.25 * (cov[i, i] + cov[NB + i, NB + i] + 2 * cov[i, NB + i]) for i in range(NB)])
    return np.std(lsq, ddof=1), np.sqrt(np.mean(var)), lsq


HM, ZM = dat.Hc.to_numpy(), sweeps.Z.to_numpy()
xu, covu, chi2u, dofu = fit("uniform", HM, ZM)
xb, covb, chi2b, dofb = fit("block", HM, ZM)
F_ = ((chi2u - chi2b) / (dofu - dofb)) / (chi2b / dofb)
pF = stats.f.sf(F_, dofu - dofb, dofb)
print(f"  uniform: chi2_red = {chi2u/dofu:.2f}   block: chi2_red = {chi2b/dofb:.2f}   "
      f"F-test p = {pF:.1e}")
print("  fitted R_T: " + ", ".join(f"{k} = {v:.1f} ohm" for k, v in zip(RT_FREE, xb[2 * NB:])))
scale = np.sqrt(max(1.0, chi2b / dofb))
obs, noise, lsq = block_spread(xb, covb * scale ** 2)
print(f"  block sqrt(LC) deviations (%): " + " ".join(f"{100*(v-lsq.mean()):+.1f}" for v in lsq))
print(f"  observed block spread {obs*100:.2f} %, of which fit noise ~{noise*100:.2f} %")

# calibrate the block spread against t with synthetic node maps
print(f"  simulation: {N_SYN_BLOCK} synthetic node maps per t, fitted the same way ...")
rt_true = dict(RT_FIXED)
rt_true.update({k: v for k, v in zip(RT_FREE, xb[2 * NB:])})
syn = {}
for t in T_GRID:
    vals = []
    for _ in range(N_SYN_BLOCK):
        L, Cn = random_line(t)
        Hs = np.empty(len(dat), complex)
        for key, g in dat.groupby("rtkey"):
            for fval, gg in g.groupby("f"):
                V, _ = line_nodes([fval], L, Cn, rt_true[key])
                Hs[gg.index] = V[0, gg.node.to_numpy()]
        Zs = np.array([line_nodes([r.f], L, Cn, rt_true[r.key])[1][0] for r in sweeps.itertuples()])
        Hs = Hs * np.exp(rng.normal(0, SIG_LNA, len(Hs)) + 1j * rng.normal(0, SPH))
        Zs = Zs * np.exp(rng.normal(0, SIG_LNZ, len(Zs)) + 1j * rng.normal(0, SIG_LNZ, len(Zs)))
        x, cov, c2, df = fit("block", Hs, Zs)
        vals.append(block_spread(x, cov * max(1, c2 / df))[0])
    syn[t] = np.array(vals)
    print(f"    t = {t:4.2f}: block spread median {np.median(syn[t])*100:.2f} % "
          f"(16-84 %: {np.percentile(syn[t],16)*100:.2f}-{np.percentile(syn[t],84)*100:.2f} %)")


def infer_t(meas, dist, tgrid):
    med = np.array([np.median(dist[t]) for t in tgrid])
    lo = np.array([np.percentile(dist[t], 16) for t in tgrid])
    hi = np.array([np.percentile(dist[t], 84) for t in tgrid])
    return np.interp(meas, med, tgrid), np.interp(meas, hi, tgrid), np.interp(meas, lo, tgrid)


T_EST = dict(ZIN_T)
T_EST["Node map (block spread)"] = infer_t(obs, syn, T_GRID)
tb, tl, th = T_EST["Node map (block spread)"]
print(f"  -> t = {tb:.2f} (16-84 %: {tl:.2f}-{th:.2f}), sqrt(LC) spread per component "
      f"{tb*SIG_PER_T*100:.1f} %")

# ============================================================== 2. dispersion scatter
print("\n2. DISPERSION SCATTER (Task 2.6 phase points)")
t26 = pd.read_csv(TASK26)
t26 = t26[t26.parity_ok.astype(bool)].sort_values("n")
n26, f26, df26 = t26.n.to_numpy(), t26.f_n.to_numpy(), t26.df_n.to_numpy()
fsin = lambda n, fc: fc * np.sin(n * np.pi / 80)
fc_m = curve_fit(fsin, n26, f26, p0=[150e3])[0][0]
scat_meas = np.sqrt(np.mean((f26 - fsin(n26, fc_m)) ** 2))
sig_vis = df26 / np.sqrt(3)            # half-range treated as a uniform bound
print(f"  measured rms scatter about f_c sin(n pi/80): {scat_meas:.0f} Hz "
      f"(visual-bound noise alone ~{np.sqrt(np.mean(sig_vis**2)):.0f} Hz)")


def scatter_of_line(L, Cn):
    V, _ = line_nodes(F_GRID, L, Cn, RT_26)
    lag = -np.unwrap(np.angle(V[:, N]))
    fn = []
    for n in n26:
        idx = np.where((lag[:-1] - n * np.pi) * (lag[1:] - n * np.pi) <= 0)[0]
        if not len(idx):
            return np.nan
        i = idx[0]
        fn.append(F_GRID[i] + (n * np.pi - lag[i]) / (lag[i + 1] - lag[i]) * (F_GRID[i + 1] - F_GRID[i]))
    fn = np.array(fn) + rng.normal(0, sig_vis)
    fc = curve_fit(fsin, n26, fn, p0=[150e3])[0][0]
    return np.sqrt(np.mean((fn - fsin(n26, fc)) ** 2))


disp = {}
for t in [0.0] + T_GRID:
    disp[t] = np.array([scatter_of_line(*random_line(t)) for _ in range(N_SYN_DISP if t else 50)])
    disp[t] = disp[t][np.isfinite(disp[t])]
    print(f"    t = {t:4.2f}: scatter median {np.median(disp[t]):.0f} Hz "
          f"(16-84 %: {np.percentile(disp[t],16):.0f}-{np.percentile(disp[t],84):.0f})")
T_EST["Dispersion scatter"] = infer_t(scat_meas, disp, [0.0] + T_GRID)
tb, tl, th = T_EST["Dispersion scatter"]
print(f"  -> t = {tb:.2f} (16-84 %: {tl:.2f}-{th:.2f})")

# ============================================================== 3. termination test
print("\n3. TERMINATION TEST: leftover swings ln|Z_meas / Z_uniform|")
term = {}
for folder, rt in TERM_DIRS.items():
    rr = []
    for p in sorted(glob.glob(os.path.join(BASE, folder, "*.CSV"))):
        f, (P1, P2, P3) = fit_phasors(p)
        rr.append((int(re.search(r"N(\d+)", os.path.basename(p))[1]), f, P1 / ((P3 - P1) / R_IN)))
    rr.sort()
    n_, f_, Z_ = map(np.array, zip(*rr))
    Lu, Cu = blocks_to_line(np.full(NB, SQ * Z0), np.full(NB, SQ / Z0))
    _, Zu = line_nodes(f_, Lu, Cu, rt - LEAD)
    term[rt] = pd.DataFrame(dict(n=n_, f=f_, lnZ=np.log(np.abs(Z_ / Zu))))
keys = list(term)
for lo_, hi_, lab in ((1, 19, "n = 1-19 (far end visible)"), (20, 31, "n = 20-31 (near cut-off)")):
    print(f"  {lab}:")
    for i in range(3):
        for j in range(i + 1, 3):
            a = term[keys[i]].query("@lo_ <= n <= @hi_").lnZ.to_numpy()
            b = term[keys[j]].query("@lo_ <= n <= @hi_").lnZ.to_numpy()
            r = np.corrcoef(a, b)[0, 1]
            print(f"    R_T {keys[i]:5.1f} vs {keys[j]:5.1f}: correlation {r:+.2f}, "
                  f"rms difference {np.sqrt(np.mean((a-b)**2)):.3f}, rms swing {np.sqrt(np.mean(a**2)):.3f}")

# ============================================================== 4. comparison
print("\n4. ALL DISORDER ESTIMATES (t = fraction of rated tolerance)")
labels = list(T_EST)
tv = np.array([T_EST[k][0] for k in labels])
te = np.array([max(1e-3, (T_EST[k][2] - T_EST[k][1]) / 2) for k in labels])
for k, v, e in zip(labels, tv, te):
    print(f"  {k:28s}: t = {v:.2f} ± {e:.2f}  -> sqrt(LC) spread per component {v*SIG_PER_T*100:.1f} ± {e*SIG_PER_T*100:.1f} %")
w = 1 / te ** 2
tm = np.sum(w * tv) / np.sum(w)
dtm = 1 / np.sqrt(np.sum(w))
chi2 = np.sum(((tv - tm) / te) ** 2)
p = stats.chi2.sf(chi2, len(tv) - 1)
print(f"  weighted mean t = {tm:.2f} ± {dtm:.2f}  ({tm*SIG_PER_T*100:.1f} ± {dtm*SIG_PER_T*100:.1f} % per component)")
print(f"  consistency: chi^2 = {chi2:.1f} for {len(tv)-1} dof, p = {p:.2f} -> "
      + ("consistent with ONE disorder level" if p > 0.05 else "NOT consistent with one level"))
print("  Note: Z_in estimates A and B share the same model ingredients (loss, Z0), so they are")
print("  not fully independent of each other; the node map and dispersion estimates are.")

# ============================================================== plots
fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
tt = np.array(T_GRID)
for d_, meas, axi, lab, unit in ((syn, obs * 100, ax[0], "Block spread of sqrt(LC)", "%"),
                                 (disp, scat_meas, ax[1], "Phase-point scatter", "Hz")):
    tg = np.array(sorted(d_))
    k = 100 if unit == "%" else 1
    med = np.array([np.median(d_[t]) for t in tg]) * k
    lo = np.array([np.percentile(d_[t], 16) for t in tg]) * k
    hi = np.array([np.percentile(d_[t], 84) for t in tg]) * k
    axi.fill_between(tg, lo, hi, color="#2c6fbb", alpha=0.2, label="Simulated lines, 16-84 %")
    axi.plot(tg, med, "o-", color="#2c6fbb", label="Simulated lines, median")
    axi.axhline(meas, color="k", ls="--", label=f"Measured: {meas:.1f} {unit}" if unit == "%" else f"Measured: {meas:.0f} {unit}")
    axi.set_xlabel("Disorder t (fraction of rated tolerance)")
    axi.set_ylabel(f"{lab} ({unit})")
    axi.grid(alpha=0.3)
    axi.legend(fontsize=8)
ax[0].set_title("1. Node map: block-to-block spread")
ax[1].set_title("2. Dispersion: scatter of the phase points")
y = np.arange(len(labels))
ax[2].errorbar(tv, y, xerr=[tv - np.array([T_EST[k][1] for k in labels]),
                            np.array([T_EST[k][2] for k in labels]) - tv], fmt="o", color="k", capsize=4)
ax[2].axvspan(tm - dtm, tm + dtm, color="#c0392b", alpha=0.2)
ax[2].axvline(tm, color="#c0392b", lw=1.5, label=f"Weighted mean t = {tm:.2f} ± {dtm:.2f}\n(χ² p = {p:.2f})")
ax[2].set_yticks(y)
ax[2].set_yticklabels(labels, fontsize=9)
ax[2].set_xlabel("Disorder t (fraction of rated tolerance)")
ax[2].set_title("All estimates of the disorder level")
ax[2].grid(alpha=0.3, axis="x")
ax[2].legend(fontsize=8)
sec = ax[2].secondary_xaxis("top", functions=(lambda t: t * SIG_PER_T * 100, lambda s: s / (SIG_PER_T * 100)))
sec.set_xlabel(r"spread of $\sqrt{LC}$ per component (%)", fontsize=9)
fig.tight_layout()
fig.savefig(out("ext3_disorder_estimates.png"), dpi=160)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4.5))
for (rt, g), mk in zip(term.items(), ("o", "^", "s")):
    ax.plot(g.f / 1e3, g.lnZ, mk + "-", ms=5, lw=1, label=f"R_T = {rt:.1f} Ω")
ax.axhline(0, color="0.5", lw=0.8)
ax.set_xlabel("Phase-point frequency (kHz)")
ax.set_ylabel(r"ln $|Z_\mathrm{meas}/Z_\mathrm{uniform\ lossy}|$")
ax.set_title("Leftover Z_in swings for three terminations\n(same pattern near cut-off = generated inside the line)")
ax.grid(alpha=0.3)
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(out("ext3_termination_test.png"), dpi=160)
plt.close(fig)

print(f"\nSaved to {RUN_DIR}")
sys.stdout = sys.__stdout__
_log.close()
