"""
Exp 15: robustness checks beyond the standard's test conditions (integer
models, 12 bits, 63 dB SNR, PH/2 and PH1).

(a) Harmonics off nominal: 1 % harmonics of orders 2 to 50 on a fundamental
    at f0 +- 1 and f0 +- 2 Hz (the standard applies them at f0 only), over
    10 noise seeds. Worst |FE| and |RFE| against the steady-state limits.
(b) Initial phase: steady-state (41 frequencies) and harmonic tests with the
    fundamental at eight initial phases instead of the standard's zero.

Usage: python exp15_robustness.py > results/exp15_robustness.txt
"""
import numpy as np

import compliance as C
import evaluate as V
import int_models as I
import signals as S
from signals import F0, quantise

I.ROCOF_W = 3
B, NOISE = 12, 0.0005
RAW = {"PH/2": lambda x: I.run_phasor_half(x, I.PhasorHalfParams()),
       "PH1": lambda x: I.run_phasor1(x, I.Phasor1Params())}


def est(raw, seed):
    return C.hold_rocof(lambda x: raw(quantise(x, B, noise_rms=NOISE, rng=np.random.default_rng(1000 + seed))))


print("(a) 1 % harmonics 2..50 on an off-nominal fundamental, 10 seeds: "
      "worst |FE| (mHz) / |RFE| (Hz/s) and margin (limits 5 mHz, 0.4 Hz/s)")
for df in (-2.0, -1.0, 1.0, 2.0):
    sigs = [S.harmonic(h, 0.01, f=F0 + df) for h in range(2, 51)]
    row = []
    for name, raw in RAW.items():
        fe = re = 0.0
        for seed in range(10):
            e = est(raw, seed)
            for s in sigs:
                a, b = V.errors(e, s)
                fe, re = max(fe, a), max(re, b)
        row.append(f"{name} {fe*1e3:5.2f}/{re:5.3f} ({max(fe/0.005, re/0.4):.2f})")
    print(f"  f = {F0+df:4.1f} Hz   " + "   ".join(row), flush=True)

print("\n(b) initial phase of the fundamental, seed 0: worst steady-state and harmonic margin")
for k in range(8):
    ph = k * np.pi / 8 * 2
    sigs = ([S.steady(F0 + d, phase=ph) for d in np.linspace(-2, 2, 41)]
            + [S.harmonic(h, 0.01, phase=ph) for h in range(2, 51)])
    row = []
    for name, raw in RAW.items():
        e = est(raw, 0)
        w = max(max(a / 0.005, b / 0.4) for a, b in (V.errors(e, s) for s in sigs))
        row.append(f"{name} {w:.2f}")
    print(f"  phase {np.degrees(ph):5.1f} deg   " + "   ".join(row), flush=True)
