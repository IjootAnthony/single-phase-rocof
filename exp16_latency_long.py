"""
Exp 16: reporting latency over a long run. The standard observes a device's
output for at least 20 minutes. The integer models are synchronous with the
sample clock, so their latency can only depend on how estimates align with
the reporting grid; here every report of a 60 s run is checked at several
input frequencies (3000 reports each), with the hardware processing time.

Usage: python exp16_latency_long.py > results/exp16_latency_long.txt
"""
import numpy as np

import compliance as C
import int_models as I
import signals as S
from signals import quantise

I.ROCOF_W = 3
B, NOISE, DUR = 12, 0.0005, 60.0
PROC = {"PH": 15 / S.FS, "PH/2": 17 / S.FS, "PH1": 17 / S.FS}
RAW = {"PH": lambda x: I.run_phasor(x, I.PhasorParams(L=10, T=16, ITER=14)),
       "PH/2": lambda x: I.run_phasor_half(x, I.PhasorHalfParams()),
       "PH1": lambda x: I.run_phasor1(x, I.Phasor1Params())}
n_rep = int((DUR - 2.0) * S.FR)
print(f"Latency over {n_rep} reports per frequency (ms): min..max, frequency / ROCOF; limit 40")
for f in (48.0, 49.3, 50.0, 51.9, 52.0):
    row = []
    for name, raw in RAW.items():
        x = quantise(S.steady(f, DUR)[1], B, noise_rms=NOISE, rng=np.random.default_rng(1))
        (tf, _), (tr, _) = raw(x)
        lf, lr = [], []
        for j in range(n_rep):
            a, b = C.latency_direct(tf, I.LAST_AVAIL["f"], tr, I.LAST_AVAIL["r"], proc=PROC[name],
                                    t0=1.0 + j / S.FR, reports=1)
            lf.append(a); lr.append(b)
        row.append(f"{name} {min(lf)*1e3:.1f}..{max(lf)*1e3:.1f} / {min(lr)*1e3:.1f}..{max(lr)*1e3:.1f}")
    print(f"  {f:4.1f} Hz   " + "   ".join(row), flush=True)
