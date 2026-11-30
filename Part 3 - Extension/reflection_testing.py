"""
Where does the variation of Z_in at the phase points come from?

Transfer-matrix (ABCD) model of the board in Fig. 2.3:
  node 0: C/2 (C0a, C0b in series) | 40 x [series R + i w L] with C at nodes 1-39 |
  node 40: C/2 (C40a, C40b in series) | termination R_T
For each model we find the model's own phase points (phase of V40/V0 = n pi)
and compute Z_in at node 0 there, then compare with the measured values.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PTS = ("task26_phase_points.csv")
meas = pd.read_csv(PTS).dropna(subset=["Zin_ohm"])
meas = meas[meas.parity_ok]
n_meas = meas.n.to_numpy()

SQ = 2.1141e-6            # sqrt(LC) from the dispersion fit
Z0 = 150.0                # sqrt(L/C) (board is labelled "150 Ohm")
L0, C0 = SQ * Z0, SQ / Z0
RT = 150.0                # termination
N = 40
F = np.linspace(500, 149e3, 6000)
rng = np.random.default_rng(1)


def response(f, L, Cn, Rser, RT):
    """Return Z_in at node 0 and H = V40/V0 for arrays of frequency f.
    L: 40 inductances; Cn: 41 node capacitances; Rser(f): series R per inductor."""
    w = 2 * np.pi * f
    A = np.ones_like(w, dtype=complex)
    B = np.zeros_like(A)
    C = np.zeros_like(A)
    D = np.ones_like(A)
    R = Rser(f)
    def mul(A, B, C, D, a, b, c, d):
        return A * a + B * c, A * b + B * d, C * a + D * c, C * b + D * d
    for i in range(N):
        A, B, C, D = mul(A, B, C, D, 1, 0, 1j * w * Cn[i], 1)          # shunt C
        A, B, C, D = mul(A, B, C, D, 1, R + 1j * w * L[i], 0, 1)       # series L
    A, B, C, D = mul(A, B, C, D, 1, 0, 1j * w * Cn[N], 1)              # end shunt
    Zin = (A * RT + B) / (C * RT + D)
    H = RT / (A * RT + B)                                             # V40 / V0
    return Zin, H


def phase_points(L, Cn, Rser, RT, nmax=31):
    Zin, H = response(F, L, Cn, Rser, RT)
    lag = -np.unwrap(np.angle(H))
    out = {}
    for n in range(1, nmax + 1):
        idx = np.where((lag[:-1] - n * np.pi) * (lag[1:] - n * np.pi) <= 0)[0]
        if len(idx):
            i = idx[0]
            t = (n * np.pi - lag[i]) / (lag[i + 1] - lag[i])
            f_n = F[i] + t * (F[i + 1] - F[i])
            z, _ = response(np.array([f_n]), L, Cn, Rser, RT)
            out[n] = (f_n, z[0])
    return out


def uniform_line():
    Cn = np.full(N + 1, C0)
    Cn[0] = Cn[N] = C0 / 2
    return np.full(N, L0), Cn


def disordered_line(tolL=0.20, tolC=0.10, dist="uniform"):
    if dist == "uniform":
        L = L0 * (1 + rng.uniform(-tolL, tolL, N))
        Cfull = C0 * (1 + rng.uniform(-tolC, tolC, N + 3))
    else:   # normal, tolerance = 2 sigma
        L = L0 * (1 + rng.normal(0, tolL / 2, N))
        Cfull = C0 * (1 + rng.normal(0, tolC / 2, N + 3))
    # 43 physical capacitors: ends are two in series
    Cn = np.empty(N + 1)
    Cn[0] = 1 / (1 / Cfull[0] + 1 / Cfull[1])
    Cn[1:N] = Cfull[2:N + 1]
    Cn[N] = 1 / (1 / Cfull[N + 1] + 1 / Cfull[N + 2])
    return L, Cn


no_loss = lambda f: 0.0 * f
dc_loss = lambda f: 0.55 + 0.0 * f                    # ~22 ohm total, from 20 Hz data
f_loss = lambda f: 0.55 + 4.0 * (f / 1e5)             # rough frequency-dependent loss


def spread(zs):
    """rms of ln(|Z_in| / R_T): a scale-free measure of the swing."""
    return np.sqrt(np.mean(np.log(np.abs(zs) / RT) ** 2))


meas_z = meas.Zin_ohm.to_numpy() * np.exp(1j * np.radians(meas.Zin_deg.to_numpy()))
print(f"MEASURED: |Z_in| {meas.Zin_ohm.min():.0f}-{meas.Zin_ohm.max():.0f} ohm, "
      f"spread rms ln(|Z|/150) = {spread(meas_z):.3f}, "
      f"phase {meas.Zin_deg.min():.0f} to {meas.Zin_deg.max():.0f} deg\n")

results = {}
for name, Rs in (("ideal (uniform, lossless)", no_loss),
                 ("uniform + DC loss 0.55 ohm", dc_loss),
                 ("uniform + frequency-dependent loss", f_loss)):
    pp = phase_points(*uniform_line(), Rs, RT)
    z = np.array([pp[n][1] for n in n_meas if n in pp])
    results[name] = pp
    print(f"{name:38s}: |Z_in| {np.abs(z).min():6.1f}-{np.abs(z).max():6.1f} ohm, "
          f"spread {spread(z):.3f}, phase {np.degrees(np.angle(z)).min():5.1f} to "
          f"{np.degrees(np.angle(z)).max():5.1f} deg")

print("\nMONTE CARLO: random components, DC loss included (300 lines each)")
mc = {}
for label, tl, tc, dist in (("tolerance +-20%/+-10%, uniform", 0.20, 0.10, "uniform"),
                            ("tolerance as 2 sigma, normal", 0.20, 0.10, "normal"),
                            ("half tolerance, uniform", 0.10, 0.05, "uniform")):
    sp, lo, hi, examples = [], [], [], []
    for _ in range(300):
        L, Cn = disordered_line(tl, tc, dist)
        pp = phase_points(L, Cn, dc_loss, RT)
        z = np.array([pp[n][1] for n in n_meas if n in pp])
        sp.append(spread(z)); lo.append(np.abs(z).min()); hi.append(np.abs(z).max())
        if len(examples) < 3:
            examples.append((L, Cn))
    sp = np.array(sp)
    mc[label] = (sp, examples)
    frac = np.mean(sp >= spread(meas_z))
    print(f"  {label:32s}: spread median {np.median(sp):.3f} "
          f"(16-84%: {np.percentile(sp,16):.3f}-{np.percentile(sp,84):.3f}), "
          f"min|Z| median {np.median(lo):.0f}, max|Z| median {np.median(hi):.0f} ohm; "
          f"fraction with spread >= measured: {frac:.2f}")

# ---------------------------------------------------------------- plots
fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
ax[0].plot(meas.f_n / 1e3, meas.Zin_ohm, "ko-", ms=5, lw=1, label="Measured", zorder=5)
for name, c in (("ideal (uniform, lossless)", "0.5"),
                ("uniform + frequency-dependent loss", "#2c6fbb")):
    pp = results[name]
    fz = np.array([[pp[n][0], abs(pp[n][1])] for n in n_meas if n in pp])
    ax[0].plot(fz[:, 0] / 1e3, fz[:, 1], "s--", ms=3, color=c, lw=1, label=name)
sp, examples = mc["tolerance +-20%/+-10%, uniform"]
for j, (L, Cn) in enumerate(examples):
    pp = phase_points(L, Cn, dc_loss, RT)
    fz = np.array([[pp[n][0], abs(pp[n][1])] for n in n_meas if n in pp])
    ax[0].plot(fz[:, 0] / 1e3, fz[:, 1], ".-", ms=3, lw=0.8, color="#c0392b", alpha=0.6,
               label="Random-component lines (examples)" if j == 0 else None)
ax[0].set_yscale("log")
ax[0].set_xlabel("Phase-point frequency (kHz)")
ax[0].set_ylabel(r"$|Z_\mathrm{in}|$ at node 0 ($\Omega$)")
ax[0].set_title(r"$|Z_\mathrm{in}|$ at the phase points")
ax[0].grid(alpha=0.3, which="both")
ax[0].legend(fontsize=8)

for (label, (sp, _)), c in zip(mc.items(), ("#c0392b", "#e67e22", "#7fa8d6")):
    ax[1].hist(sp, bins=30, histtype="step", lw=1.5, color=c, label=label, density=True)
ax[1].axvline(spread(meas_z), color="k", lw=2, label="Measured")
for name, c in (("ideal (uniform, lossless)", "0.5"),
                ("uniform + frequency-dependent loss", "#2c6fbb")):
    pp = results[name]
    z = np.array([pp[n][1] for n in n_meas if n in pp])
    ax[1].axvline(spread(z), color=c, ls="--", lw=1.2, label=name)
ax[1].set_xlabel(r"Spread: rms of $\ln(|Z_\mathrm{in}|/R_T)$ over the phase points")
ax[1].set_ylabel("Probability density (Monte Carlo)")
ax[1].set_title("How big a swing does each model produce?")
ax[1].legend(fontsize=7.5)
ax[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig("reflections.png", dpi=160)