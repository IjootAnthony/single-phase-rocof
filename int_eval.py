"""
Experiment 3: integer models against the P-class limits, versus ADC bits.

Usage: python int_eval.py [noise_rms_pu]
"""
import sys
import numpy as np
import evaluate as V
import int_models as I
from signals import quantise, F0

noise = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
FLL_A = int(sys.argv[2]) if len(sys.argv) > 2 else 15


def calibrate_fll_int(B):
    from signals import ramp
    t, x, f_ref, _, valid = ramp(0.5, F0 - 1, F0 + 1, pre=2.0)
    q = quantise(x, B)
    (tf, f), _ = I.run_fll(q, FLL_A - B + 1, I.FLLParams(A=FLL_A), delay=0.0)
    lag = np.interp(tf, t, f_ref) - f
    m = (tf > t[valid][0] + 0.5) & (tf < t[valid][-1] - 0.2)
    return float(np.median(lag[m]) / 0.5)


for B in (8, 10, 12, 14, 16):
    rng = np.random.default_rng(B)
    prep = lambda x, B=B: quantise(x, B, noise_rms=noise, rng=rng)
    I.FLL_INT_DELAY = calibrate_fll_int(B)
    ests = {"zc": I.run_zc, "phasor": I.run_phasor,
            "fll": lambda q, B=B: I.run_fll(q, FLL_A - B + 1, I.FLLParams(A=FLL_A))}
    res = V.run(ests, "P", prep)
    for name, row in res.items():
        ok = all((lf is None or row[t][0] <= lf) and (lr is None or row[t][1] <= lr)
                 for t, (lf, lr) in V.LIMITS["P"].items() if t in row)
        cells = "  ".join(f"{t[:4]} {row[t][0]*1e3:7.2f}/{row[t][1]:6.3f}" for t in row)
        print(f"B={B:<3}{name:<7}{cells}  {'PASS' if ok else 'fail'}", flush=True)
