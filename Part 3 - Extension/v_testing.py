import pandas as pd
import matplotlib.pyplot as plt

d = pd.read_csv("task26_file_fits.csv")

emf = d["V_open"].mean()                     # ~1.984 V
d["V_emf"] = d["V_open"].fillna(emf)         # constant generator, so fill the gaps
d["T"] = d["A_out"] / d["V_emf"]             # V_out / V_EMF, the cleanest transmission measure

# average the two bounds of each phase point
pts = d.groupby("n").agg(f=("f", "mean"), T=("T", "mean"), dT=("T", "std")).reset_index()
print(pts)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
ax1.errorbar(pts.f / 1e3, pts["T"], yerr=pts.dT.fillna(0), fmt="o", ms=4, capsize=2)
ax1.set_xlabel("Frequency (kHz)")
ax1.set_ylabel(r"$V_\mathrm{out}/V_\mathrm{EMF}$")
ax1.grid(alpha=0.3)

# check of the circuit model: |V1| should be about 3|V3| - 2 V_EMF
c3 = d.dropna(subset=["A_gen"])
ax2.plot(c3.A_gen, c3.A_in, "o", ms=4, label="data")
x = c3.A_gen.sort_values()
ax2.plot(x, 3 * x - 2 * emf, "-", label=r"$3V_3 - 2V_\mathrm{EMF}$")
ax2.set_xlabel(r"$|V_3|$ (V)")
ax2.set_ylabel(r"$|V_1|$ (V)")
ax2.legend()
ax2.grid(alpha=0.3)

fig.tight_layout()
plt.show()