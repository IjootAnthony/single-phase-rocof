"""
Exp 14: spread of the worst P-class accuracy margin over noise seeds.

Every other experiment draws its noise from one fixed seed per bit width, so
each margin is one sample of a random maximum. Here PH/2 and PH1 (integer
models) run the full P-class accuracy suite at 63 dB SNR (0.0005 p.u. rms)
with seeds 0..NSEED-1, at 12 and 11 bits. Worst margin = largest |FE| or
|RFE| over all accuracy tests divided by its limit; below 1 passes.

Usage: [NOISE=0.0005] [BITS=12,11] [DESIGNS=PH/2,PH1] python exp14_seeds.py [NSEED]
  > results/exp14_seeds.txt
"""
import sys

import numpy as np

import compliance as C
import evaluate as V
import int_models as I
from signals import quantise

I.ROCOF_W = 3
import os
NOISE = float(os.environ.get("NOISE", 0.0005))
BITS = [int(b) for b in os.environ.get("BITS", "12,11").split(",")]
NSEED = int(sys.argv[1]) if len(sys.argv) > 1 else 20
ALL = {"PH/2": lambda x: I.run_phasor_half(x, I.PhasorHalfParams()),
       "PH1": lambda x: I.run_phasor1(x, I.Phasor1Params())}
RAW = {k: v for k, v in ALL.items() if k in os.environ.get("DESIGNS", "PH/2,PH1").split(",")}
SNR = 20 * np.log10(0.707 / NOISE)


def worst(res):
    m = 0.0
    for t, (lf, lr) in V.LIMITS["P"].items():
        if t not in res or t == "oob":
            continue
        fe, re = res[t]
        m = max(m, fe / lf if lf else 0.0, re / lr if lr else 0.0)
    return m


print(f"P class, {SNR:.0f} dB SNR, {NSEED} noise seeds; worst accuracy margin (limit 1)")
for B in BITS:
    for name, raw in RAW.items():
        ms = []
        for seed in range(NSEED):
            est = C.hold_rocof(lambda x, raw=raw, B=B, seed=seed: raw(
                quantise(x, B, noise_rms=NOISE, rng=np.random.default_rng(1000 + seed))))
            ms.append(worst(V.run({name: est}, "P")[name]))
        ms = np.array(ms)
        print(f"  B={B} {name:<5} median {np.median(ms):.2f}  95th pct {np.percentile(ms, 95):.2f}"
              f"  max {ms.max():.2f}  pass {int((ms <= 1).sum())}/{NSEED}", flush=True)
