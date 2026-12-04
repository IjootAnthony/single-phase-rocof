"""
Results table and numbers quoted in the text, read from the Exp 6 output
(results/exp6_int_P_63dB.txt and exp6_int_P_57dB.txt), so that no number in
the paper is typed by hand. Writes table_results.tex and numbers.tex.
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results")
ORDER = ["zc", "phasor", "fll", "phasorh", "phasor1"]
LABEL = {"zc": "ZC", "phasor": "PH", "fll": "FLL", "phasorh": "PH/2", "phasor1": "PH1"}
TESTS = [("steady", "Steady state", 5, 0.4), ("harmonic", "Harmonics", 5, 0.4),
         ("mod_amp", "Ampl. modulation", 60, 2.3), ("mod_phase", "Phase modulation", 60, 2.3),
         ("ramp", "Ramp", 10, 0.4)]


def parse(paths, B):
    out = {}
    if isinstance(paths, str):
        paths = [paths]
    lines = [l.replace("phasorhsteady", "phasorh steady").replace("phasor1steady", "phasor1 steady")
             for p in paths for l in open(p)]
    for line in lines:
        m = re.match(rf"P B={B}\s*(\w+?)\s*steady", line)
        if not m:
            continue
        k = m.group(1)
        d = {t: (float(a), float(b)) for t, a, b in re.findall(r"(\w+) ([\d.]+)/([\d.]+)", line)}
        r = re.search(r"resp ([\d.inf]+)/([\d.inf]+) ms\s+lat ([\d.]+)/([\d.]+)", line)
        d["resp"] = (float(r.group(1)), float(r.group(2)))
        d["lat"] = (float(r.group(3)), float(r.group(4)))
        out[k] = d
    return out


def cell(v, lim, fmt):
    s = fmt.format(v)
    return s if v <= lim else r"\textbf{" + s + "}"


def main():
    r = parse([os.path.join(RES, "exp6_int_P_63dB.txt"),
               os.path.join(RES, "exp6_int_P_63dB_phasor1.txt")], 12)
    lines = [r"\begin{table*}[t]",
             r"\caption{P-class results of the integer models (identical to the hardware) at 12 bits "
             r"and 63\,dB SNR. Each entry: max $|$FE$|$ (mHz) / max $|$RFE$|$ (Hz/s); "
             r"timing in ms, frequency / ROCOF. Bold: outside the limit.}",
             r"\label{tab:results}", r"\centering",
             r"\begin{tabular}{@{}l" + "c" * len(ORDER) + r"c@{}}", r"\toprule",
             "Test & " + " & ".join(LABEL[k] for k in ORDER) + r" & Limit \\", r"\midrule"]
    for t, name, lf, lr in TESTS:
        row = [cell(r[k][t][0], lf, "{:.2f}") + " / " + cell(r[k][t][1], lr, "{:.2f}") for k in ORDER]
        lines.append(f"{name} & " + " & ".join(row) + f" & {lf} / {lr}" + r" \\")
    lines.append(r"\midrule")
    row = [cell(r[k]["resp"][0], 90, "{:.0f}") + " / " + cell(r[k]["resp"][1], 120, "{:.0f}") for k in ORDER]
    lines.append("Step response & " + " & ".join(row) + r" & 90 / 120 \\")
    row = [cell(r[k]["lat"][0], 40, "{:.1f}") + " / " + cell(r[k]["lat"][1], 40, "{:.1f}") for k in ORDER]
    lines.append("Latency & " + " & ".join(row) + r" & 40 / 40 \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    open(os.path.join(HERE, "table_results.tex"), "w").write("\n".join(lines) + "\n")

    r57 = parse([os.path.join(RES, "exp6_int_P_57dB.txt"),
                 os.path.join(RES, "exp6_int_P_57dB_phasor1.txt")], 12)
    h = r57["phasorh"]
    worst = max(((t, h[t][0] / lf, h[t][1] / lr) for t, _, lf, lr in TESTS), key=lambda z: max(z[1], z[2]))
    t, fr, rr = worst
    nums = {
        "LATzc": rf"{r['zc']['lat'][0]:.1f}\,ms for frequency and {r['zc']['lat'][1]:.1f}\,ms for ROCOF",
        "LATfll": rf"{r['fll']['lat'][0]:.1f}\,ms for frequency and {r['fll']['lat'][1]:.1f}\,ms for ROCOF",
        "FEfiftyseven": rf"{h[t][0]:.2f}\,mHz and {h[t][1]:.2f}\,Hz/s in the {dict((a, b.lower()) for a, b, _, _ in TESTS)[t]} test",
    }
    open(os.path.join(HERE, "numbers.tex"), "w").write(
        "".join(rf"\newcommand{{\{k}}}{{{v}}}" + "\n" for k, v in nums.items()))
    design_space()
    for k in ORDER:
        print(k, r[k])
    print(nums)


TEST_NAME = {"steady": "steady state", "harmonic": "harmonics", "mod_amp": "ampl. mod.",
             "mod_phase": "phase mod.", "ramp": "ramp"}


def _verdict(worst, wt, ra, rb, la, lb):
    """Failure reasons for one design point (P-class limits)."""
    why = []
    if float(worst) > 1:
        why.append(TEST_NAME[wt])
    if float(ra) > 90 or float(rb) > 120:
        why.append("response")
    if float(la) > 40 or float(lb) > 40:
        why.append("latency")
    return "pass" if not why else ", ".join(why)


def _ms(v, lim):
    v = float(v)
    s = "n.s." if v > 1000 else f"{v:.0f}"
    return s if v <= lim else r"\textbf{" + s + "}"


def design_space():
    """Table of the phasor design space (Exp 8), ROCOF baseline one cycle."""
    rows = []
    for win, name in (("tri2", "2-cycle triangle"), ("tri1", "1-cycle triangle"), ("box1", "1-cycle boxcar")):
        for line in open(os.path.join(RES, f"exp8_{win}.txt")):
            m = re.match(r"\w+ Df=([\d.]+)cyc Dr=1.0cyc\s+worst ([\d.]+) \((\w+)\)\s+resp (\d+)/(\d+) ms"
                         r"\s+lat ([\d.]+)/([\d.]+) ms", line)
            if m:
                rows.append((name, *m.groups()))
    lines = [r"\begin{table}[t]",
             r"\caption{Phasor design space: floating-point filters after a 12-bit quantizer, 63\,dB SNR, "
             r"ROCOF baseline one cycle. Worst: largest $|$FE$|$ or $|$RFE$|$ divided by its limit over all "
             r"accuracy tests. f/R: frequency/ROCOF. Latency of the floating-point models plus $t_p = 2.7$\,ms; "
             r"for PH/2 and PH1 it is one sample (0.2\,ms) below the hardware values of "
             r"Table~\ref{tab:results}. "
             r"Bold: outside a limit.}",
             r"\label{tab:design}", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{2.5pt}",
             r"\begin{tabular}{@{}llrccl@{}}", r"\toprule",
             r"Filter & $D_f$ & Worst & Response & Latency & Fails on \\",
             r" & (cyc.) & & f/R (ms) & f/R (ms) & \\", r"\midrule"]
    last = None
    for name, df, worst, wt, ra, rb, la, lb in rows:
        df_s = {"0.5": "0.5", "1.0": "1", "2.0": "2"}[df]
        w = worst if float(worst) <= 1 else r"\textbf{" + worst + "}"
        lat = lambda v: f"{float(v):.1f}" if float(v) <= 40 else r"\textbf{" + f"{float(v):.1f}" + "}"
        lines.append(("" if name == last else name) + f" & {df_s} & {w} & {_ms(ra, 90)}/{_ms(rb, 120)} & "
                     f"{lat(la)}/{lat(lb)} & {_verdict(worst, wt, ra, rb, la, lb)}" + r" \\")
        last = name
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(HERE, "table_design.tex"), "w").write("\n".join(lines) + "\n")
    fll_sweep()


def fll_sweep():
    """Table of the FLL gain sweep (Exp 9)."""
    rows = []
    for f in ("exp9_fll_a.txt", "exp9_fll_b.txt"):
        for line in open(os.path.join(RES, f)):
            m = re.match(r"gamma=(\d+)\s+avg=(\d)\s+loop delay\s+([\d.]+) ms\s+worst ([\d.]+) \((\w+)\)\s+"
                         r"resp (\d+)/(\d+)\s+lat ([\d.]+)/([\d.]+)", line)
            if m:
                rows.append(m.groups())
    lines = [r"\begin{table}[t]",
             r"\caption{FLL loop gain and output averaging (floating point after a 12-bit quantizer, 63\,dB SNR, "
             r"three-cycle ROCOF fit). Latency includes the 2.1\,ms hardware processing time.}",
             r"\label{tab:fll}", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{@{}rcrrccl@{}}", r"\toprule",
             r"$\gamma$ & Avg. & Loop & Worst & Response & Latency & Fails on \\",
             r" & (cyc.) & lag (ms) & & f/R (ms) & f/R (ms) & \\", r"\midrule"]
    for g, avg, d, worst, wt, ra, rb, la, lb in sorted(rows, key=lambda r: (int(r[0]), r[1])):
        w = worst if float(worst) <= 1 else r"\textbf{" + worst + "}"
        lat = lambda v: f"{float(v):.1f}" if float(v) <= 40 else r"\textbf{" + f"{float(v):.1f}" + "}"
        lines.append(f"{g} & {avg} & {float(d):.1f} & {w} & {_ms(ra, 90)}/{_ms(rb, 120)} & "
                     f"{lat(la)}/{lat(lb)} & {_verdict(worst, wt, ra, rb, la, lb)}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(HERE, "table_fll.tex"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
