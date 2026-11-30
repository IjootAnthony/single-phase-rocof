"""
fig_ripple.pdf: steady-state frequency error of the two-cycle-filter phasor
estimator versus frequency offset, for frequency baselines of half, one and
two cycles (float, no noise), against the prediction of Section II:
    e_f = rho |sin(2 pi f D)| / (pi D),  rho = |H(f + f0)| / |H(f - f0)|
(the image rotates against the wanted term at (f + f0) + (f - f0) = 2f).
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.size": 8})
import numpy as np


HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import estimators as E
import evaluate as V
import signals as S

N, FS, F0 = E.N, S.FS, S.F0
h = 1 - np.abs(np.arange(-(N - 1), N)) / N
h /= h.sum()


def H(f):
    k = np.arange(len(h))
    return abs(np.sum(h * np.exp(-2j * np.pi * f / FS * k)))


dfs = np.linspace(-2, 2, 21)
dfs = dfs[np.abs(dfs) > 1e-9]
D_SET = [(N // 2, "half cycle", "#eda100", "D", ":"), (N, "one cycle", "#1baf7a", "^", "-."),
         (2 * N, "two cycles", "#eb6834", "s", "--")]
fig, ax = plt.subplots(figsize=(3.4, 1.75))
rows = []
for D, lab, col, mk, ls in D_SET:
    meas, pred = [], []
    for d in dfs:
        f = F0 + d
        sig = S.steady(f, 2.0)
        fe, _ = V.errors(lambda x: E.phasor_ds(x, "tri2", D, N), sig)
        rho = H(f + F0) / H(f - F0)
        meas.append(fe * 1e3)
        pred.append(rho * abs(np.sin(2 * np.pi * f * D / FS)) / (np.pi * D / FS) * 1e3)
        rows.append((lab, d, fe * 1e3, pred[-1]))
    ax.plot(dfs, meas, ls="none", marker=mk, ms=4, color=col, label=f"$D$ = {lab}")
    ax.plot(dfs, pred, ls=ls, lw=1.2, color=col)
ax.plot([], [], color="#666666", lw=1.2, label="prediction, (1)")
ax.set_xlabel("Frequency offset $f - f_0$ (Hz)")
ax.set_ylabel("max |FE| (mHz)")
ax.set_ylim(0, 2.2)
ax.spines[["top", "right"]].set_visible(False)
ax.yaxis.grid(True, color="#e4e4e0", lw=0.6)
ax.set_axisbelow(True)
ax.legend(fontsize=6.5, frameon=False, loc="upper center")
fig.tight_layout(pad=0.3)
fig.savefig(os.path.join(HERE, "fig_ripple.pdf"))
fig.savefig(os.path.join(HERE, "fig_ripple.png"), dpi=200)
with open(os.path.join(os.path.dirname(HERE), "results", "exp10_ripple.txt"), "w") as fh:
    fh.write("baseline  df_Hz  measured_mHz  predicted_mHz\n")
    for r in rows:
        fh.write(f"{r[0]:<11}{r[1]:+.1f}  {r[2]:.3f}  {r[3]:.3f}\n")
for r in rows:
    if abs(abs(r[1]) - 2) < 1e-9 or abs(abs(r[1]) - 1) < 1e-9:
        print(r)
