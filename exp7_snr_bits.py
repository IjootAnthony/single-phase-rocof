"""
Exp 7: worst P-class accuracy margin of the integer models versus ADC bits
and input SNR (white noise before the ADC). For every design, bit width and
noise level, the worst ratio over all P-class accuracy tests of
max|FE| / limit and max|RFE| / limit (pass <= 1). Timing does not depend on
bits or noise (Exp 6) and is not repeated.

SNR is quoted for a 1 p.u. sinusoid: SNR = 20 log10((1/sqrt 2) / noise_rms).

Output: results/exp7_snr_bits.csv
Usage: python exp7_snr_bits.py [designs] [bits] [noise_rms list]
"""
import csv
import os
import sys

import numpy as np

import compliance as C
import evaluate as V
import int_models as I
import signals as S
from signals import quantise

I.ROCOF_W = 3
designs = sys.argv[1].split(",") if len(sys.argv) > 1 else ["zc", "phasor", "phasorh", "fll"]
bits = [int(b) for b in sys.argv[2].split(",")] if len(sys.argv) > 2 else [8, 10, 12, 14]
noises = [float(v) for v in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0.0, 0.00025, 0.0005, 0.001, 0.002]
FLL_A = 15
OUT = "results/exp7_snr_bits.csv"


def calibrate_fll_int(B):
    t, x, f_ref, _, valid = S.ramp(0.5, S.F0 - 1, S.F0 + 1, pre=2.0)
    (tf, f), _ = I.run_fll(quantise(x, B), FLL_A - B + 1, I.FLLParams(A=FLL_A), delay=0.0)
    lag = np.interp(tf, t, f_ref) - f
    m = (tf > t[valid][0] + 0.5) & (tf < t[valid][-1] - 0.2)
    return float(np.median(lag[m]) / 0.5)


new = not os.path.exists(OUT)
with open(OUT, "a", newline="") as fh:
    w = csv.writer(fh)
    if new:
        w.writerow(["design", "bits", "noise_rms", "snr_db", "worst_fe_ratio", "worst_rfe_ratio",
                    "worst_ratio", "worst_test"])
    for B in bits:
        I.FLL_INT_DELAY = calibrate_fll_int(B)
        raw = {"zc": lambda x: I.run_zc(x, I.ZCParams(G=2, F=8)),
               "phasor": lambda x: I.run_phasor(x, I.PhasorParams(L=10, T=16, ITER=14)),
               "phasorh": lambda x: I.run_phasor_half(x, I.PhasorHalfParams()),
               "fll": lambda x, B=B: I.run_fll(x, FLL_A - B + 1, I.FLLParams(A=FLL_A, C=24, R=16))}
        for nz in noises:
            ests = {k: C.hold_rocof(lambda x, f=raw[k], B=B, nz=nz: f(
                quantise(x, B, noise_rms=nz, rng=np.random.default_rng(B)))) for k in designs}
            res = V.run(ests, "P")
            for k, row in res.items():
                rf, rr, wt = 0.0, 0.0, ""
                for t, (lf, lr) in V.LIMITS["P"].items():
                    if t not in row:
                        continue
                    if lf and row[t][0] / lf > rf:
                        rf = row[t][0] / lf
                    if lr and row[t][1] / lr > rr:
                        rr = row[t][1] / lr
                    if max(row[t][0] / lf if lf else 0, row[t][1] / lr if lr else 0) >= max(rf, rr):
                        wt = t
                snr = 20 * np.log10((1 / np.sqrt(2)) / nz) if nz else float("inf")
                w.writerow([k, B, nz, f"{snr:.1f}", f"{rf:.3f}", f"{rr:.3f}", f"{max(rf, rr):.3f}", wt])
                fh.flush()
                print(k, B, nz, f"{max(rf, rr):.3f}", wt, flush=True)
