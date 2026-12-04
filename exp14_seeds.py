"""
Exp 14: spread of the worst P-class accuracy margin over noise seeds.

Every other experiment draws its noise from one fixed seed per bit width, so
each margin is one sample of a random maximum. Here PH/2 and PH1 (integer
models) run the full P-class accuracy suite with seeds START..START+NSEED-1.
Worst margin = largest |FE| or |RFE| over all accuracy tests divided by its
limit; below 1 passes. One line per seed; exp14_summary.py collects them.

Optional impairments, all at once for the combined front-end case:
  DC   DC offset at the input, fraction of the amplitude (e.g. 0.01)
  PPM  sample clock fast by PPM parts per million: the converter samples at
       fs (1 + eps) while the estimator assumes fs, so every frequency is seen
       divided by (1 + eps); references stay at the true values.

Usage: [NOISE=0.0005] [BITS=12] [DESIGNS=PH/2,PH1] [START=0] [DC=0] [PPM=0]
       python exp14_seeds.py NSEED > results/seeds/<name>.txt
"""
import os
import sys

import numpy as np

import compliance as C
import evaluate as V
import int_models as I
import signals as S
from signals import quantise

I.ROCOF_W = 3
NOISE = float(os.environ.get("NOISE", 0.0005))
BITS = [int(b) for b in os.environ.get("BITS", "12").split(",")]
START = int(os.environ.get("START", 0))
DC = float(os.environ.get("DC", 0.0))
PPM = float(os.environ.get("PPM", 0.0))
NSEED = int(sys.argv[1]) if len(sys.argv) > 1 else 20
ALL = {"PH/2": lambda x: I.run_phasor_half(x, I.PhasorHalfParams()),
       "PH1": lambda x: I.run_phasor1(x, I.Phasor1Params())}
RAW = {k: v for k, v in ALL.items() if k in os.environ.get("DESIGNS", "PH/2,PH1").split(",")}
SNR = 20 * np.log10(0.707 / NOISE)


def make_suite():
    """P-class suite; with PPM != 0 the signals are sampled by a clock that
    runs fast, and the time axis is the estimator's (nominal) one."""
    if not PPM:
        return V.suite("P")
    eps = PPM * 1e-6
    fs0 = S.FS
    S.FS = fs0 * (1 + eps)
    try:
        tests = V.suite("P")
    finally:
        S.FS = fs0
    return {k: [(s[0] * (1 + eps),) + tuple(s[1:]) for s in sigs] for k, sigs in tests.items()}


TESTS = make_suite()


def worst(est):
    m, where = 0.0, ""
    for test, sigs in TESTS.items():
        lf, lr = V.LIMITS["P"][test]
        if lf is None:
            continue
        for s in sigs:
            fe, re = V.errors(est, s)
            w = max(fe / lf, re / lr)
            if w > m:
                m, where = w, test
    return m, where


print(f"# P class, {SNR:.0f} dB SNR, DC {DC*100:.1f} %, clock {PPM:+.0f} ppm, "
      f"seeds {START}..{START + NSEED - 1}; worst accuracy margin (limit 1)")
for B in BITS:
    for name, raw in RAW.items():
        for seed in range(START, START + NSEED):
            est = C.hold_rocof(lambda x, raw=raw, B=B, seed=seed: raw(
                quantise(x + DC, B, noise_rms=NOISE, rng=np.random.default_rng(1000 + seed))))
            m, where = worst(est)
            print(f"B={B} {name} seed={seed} margin={m:.4f} test={where}", flush=True)
