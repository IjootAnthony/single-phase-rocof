"""
Figures for the ISIE paper, read from the results files.

fig_latency.pdf  measured frequency and ROCOF latency per design, 12 bits,
                 63 dB (results/exp6_int_P_63dB.txt), against the 40 ms limit
fig_accuracy.pdf worst P-class accuracy ratio (max over tests of |FE|/limit
                 and |RFE|/limit) versus ADC bits, one panel per input SNR
                 (results/exp7_snr_bits.csv)
"""
import csv
import os
import re

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results")

ORDER = ["zc", "phasor", "fll", "phasorh", "phasor1"]
LABEL = {"zc": "ZC", "phasor": "PH", "fll": "FLL", "phasorh": "PH/2", "phasor1": "PH1"}
# categorical slots 1-4 (validated: CVD and normal-vision separation pass);
# markers and line styles carry identity in print
COLOR = {"zc": "#2a78d6", "phasor": "#eb6834", "fll": "#1baf7a", "phasorh": "#eda100", "phasor1": "#e87ba4"}
MARK = {"zc": "o", "phasor": "s", "fll": "^", "phasorh": "D", "phasor1": "v"}
LS = {"zc": "-", "phasor": "--", "fll": "-.", "phasorh": ":", "phasor1": (0, (5, 1, 1, 1, 1, 1))}
INK, MUTED, GRID = "#222222", "#666666", "#e4e4e0"

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})


def latency_fig():
    lat = {}
    for line in (l.replace("phasorhsteady", "phasorh steady").replace("phasor1steady", "phasor1 steady")
                 for f in ("exp6_int_P_63dB.txt", "exp6_int_P_63dB_phasor1.txt")
                 for l in open(os.path.join(RES, f))):
        m = re.match(r"P B=12\s*(\w+)\s.*lat ([\d.]+)/([\d.]+) ms", line)
        if m:
            lat[m.group(1)] = (float(m.group(2)), float(m.group(3)))
    fig, ax = plt.subplots(figsize=(3.4, 1.75))
    y = range(len(ORDER))
    h = 0.36
    for i, k in enumerate(ORDER):
        lf, lr = lat[k]
        ax.barh(i + h / 2 + 0.02, lf, h, color=COLOR[k], edgecolor="white", linewidth=1)
        ax.barh(i - h / 2 - 0.02, lr, h, color=COLOR[k], alpha=0.45, edgecolor="white",
                linewidth=1, hatch="///")
        ax.text(lf + 0.8, i + h / 2 + 0.02, f"{lf:.1f}", va="center", fontsize=7, color=INK)
        ax.text(lr + 0.8, i - h / 2 - 0.02, f"{lr:.1f}", va="center", fontsize=7, color=INK)
    ax.axvline(40, color=INK, lw=1)
    ax.text(40.6, len(ORDER) - 0.45, "P-class limit 40 ms", fontsize=7, color=INK, va="bottom")
    ax.set_yticks(list(y))
    ax.set_yticklabels([LABEL[k] for k in ORDER])
    ax.set_xlabel("Reporting latency (ms)")
    ax.set_xlim(0, 72)
    ax.set_ylim(-0.7, len(ORDER) - 0.1)
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor="#999999", label="frequency"),
                       Patch(facecolor="#999999", alpha=0.45, hatch="///", label="ROCOF")],
              loc="upper right", fontsize=7, frameon=False, bbox_to_anchor=(1.0, 0.93))
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(HERE, "fig_latency.pdf"))
    fig.savefig(os.path.join(HERE, "fig_latency.png"), dpi=200)


LIMITS = {"steady": (5, 0.4), "harmonic": (5, 0.4), "mod_amp": (60, 2.3),
          "mod_phase": (60, 2.3), "ramp": (10, 0.4)}


def worst_ratios(files):
    """design -> {bits: worst over tests of max(|FE|/limit, |RFE|/limit)}"""
    out = {}
    for path in files:
        for line in open(os.path.join(RES, path)):
            line = line.replace("phasorhsteady", "phasorh steady").replace("phasor1steady", "phasor1 steady")
            m = re.match(r"P B=(\d+)\s+(\w+)\s+steady", line)
            if not m:
                continue
            vals = dict((t, (float(a), float(b))) for t, a, b in
                        re.findall(r"(\w+) ([\d.]+)/([\d.]+)", line))
            w = max(max(vals[t][0] / lf, vals[t][1] / lr) for t, (lf, lr) in LIMITS.items())
            out.setdefault(m.group(2), {})[int(m.group(1))] = w
    return out


def accuracy_fig():
    panels = [("quantization only", ["exp6_int_P_noiseless_a.txt", "exp6_int_P_noiseless_b.txt",
                                     "exp6_int_P_noiseless_phasor1.txt"]),
              ("white noise, 63 dB SNR", ["exp6_int_P_63dB.txt", "exp6_int_P_63dB_phasor1.txt",
                                          "exp6_int_P_63dB_phasorh_B11.txt"])]
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.75), sharey=True)
    for ax, (title, files) in zip(axes, panels):
        data = worst_ratios(files)
        for k in ORDER:
            pts = sorted(data.get(k, {}).items())
            if pts:
                ax.plot(*zip(*pts), color=COLOR[k], ls=LS[k], marker=MARK[k], ms=4, lw=1.5,
                        label=LABEL[k])
        ax.axhline(1.0, color=INK, lw=0.8)
        ax.set_title(title, fontsize=7.5, color=INK)
        ax.set_yscale("log")
        ax.set_yticks([0.5, 1, 2, 5])
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xticks([8, 10, 11, 12])
        ax.set_xlim(7.5, 12.5)
        ax.set_xlabel("ADC bits")
        ax.yaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("worst error / limit")
    axes[0].legend(fontsize=6.5, frameon=False, loc="upper right")
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(HERE, "fig_accuracy.pdf"))
    fig.savefig(os.path.join(HERE, "fig_accuracy.png"), dpi=200)


if __name__ == "__main__":
    import sys
    if "latency" in sys.argv[1:] or len(sys.argv) == 1:
        latency_fig()
    if "accuracy" in sys.argv[1:] or len(sys.argv) == 1:
        accuracy_fig()
