"""
Experiment 2: ADC resolution needed by each estimator.

Input = test signal + optional white noise, quantised to B bits over +-1.25
p.u. Estimators run in floating point on the integer samples (internal word
length is studied in hardware). For each class and B we report the largest
FE/RFE over the class's tests and whether every limit is met.

Usage: python bits_sweep.py [noise_rms_pu]
"""
import sys
import numpy as np
import estimators as E
import evaluate as V
from signals import quantise

noise = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
E.FLL_DELAY = E.calibrate_fll()
print(f"ADC model: +-1.25 p.u., white noise {noise} p.u. rms; FLL delay {E.FLL_DELAY*1e3:.1f} ms")
for cls in ("P", "M"):
    print(f"\nClass {cls}: worst FE (mHz) / RFE (Hz/s) per test; PASS = every limit met "
          f"({'OOB excluded' if cls == 'M' else ''})")
    for B in (6, 8, 10, 12, 14, 16):
        rng = np.random.default_rng(B)
        prep = lambda x, B=B: quantise(x, B, noise_rms=noise, rng=rng)
        res = V.run(E.ESTIMATORS, cls, prep)
        for name, row in res.items():
            ok = all((lf is None or row[t][0] <= lf) and (lr is None or row[t][1] <= lr)
                     for t, (lf, lr) in V.LIMITS[cls].items() if t in row and t != "oob")
            cells = "  ".join(f"{t[:4]} {row[t][0]*1e3:7.2f}/{row[t][1]:6.3f}" for t in row if t != "oob")
            print(f"B={B:<3}{name:<7}{cells}  {'PASS' if ok else 'fail'}")
