"""
Exp 12: timing imperfections (integer models, 12 bits, 63 dB SNR).

(a) Sample-clock frequency error eps: the estimator assumes fs, the converter
    runs at fs (1 + eps), so a grid at f is seen as f / (1 + eps). Worst
    steady-state |FE| over f0 +- 2 Hz, against the 5 mHz limit.
(b) Sampling jitter: Gaussian timing error of rms sigma on every sample.
    Worst steady-state |FE| / limit and |RFE| / limit over f0 +- 2 Hz.
(c) Misalignment of the cycle counter with the reporting grid by d samples:
    the estimates are no longer tagged at the reporting instants, reports
    interpolate, and the latency grows (compliance.latency_direct).

Usage: python exp12_timing.py > results/exp12_timing.txt
"""
import numpy as np

import compliance as C
import evaluate as V
import int_models as I
import signals as S
from signals import F0, FS, quantise

I.ROCOF_W = 3
B, NOISE = 12, 0.0005
PROC = 17 / FS
DESIGNS = {
    "PH": (lambda x, k0=None: I.run_phasor(x, I.PhasorParams(L=10, T=16, ITER=14, **({} if k0 is None else {"K0": k0}))),
           I.N - 1, 15 / FS),
    "PH/2": (lambda x, k0=None: I.run_phasor_half(x, I.PhasorHalfParams(**({} if k0 is None else {"K0": k0}))),
             31, 17 / FS),
    "PH1": (lambda x, k0=None: I.run_phasor1(x, I.Phasor1Params(**({} if k0 is None else {"K0": k0}))),
            I.N - 1, 17 / FS),
}
FREQS = np.linspace(F0 - 2, F0 + 2, 41)


def q(x):
    return quantise(x, B, noise_rms=NOISE, rng=np.random.default_rng(B))


def steady_worst(run, make_signal):
    fe = re = 0.0
    for f in FREQS:
        t, x, f_ref, r_ref, valid = make_signal(f)
        e = V.errors(C.hold_rocof(lambda xx: run(q(xx))), (t, x, f_ref, r_ref, valid))
        fe, re = max(fe, e[0]), max(re, e[1])
    return fe, re


print("(a) sample-clock frequency error: worst steady-state FE (mHz), limit 5 mHz")
for ppm in (0, 20, 50, 100):
    eps = ppm * 1e-6
    row = []
    for name, (run, _, _) in DESIGNS.items():
        def sig(f, eps=eps):
            t, x, fr, rr, v = S.steady(f / (1 + eps))
            return t, x, np.full_like(t, f), rr, v
        fe, _ = steady_worst(run, sig)
        row.append(f"{name} {fe * 1e3:5.2f}")
    print(f"  {ppm:>4} ppm   " + "   ".join(row), flush=True)

print("\n(b) sampling jitter: worst steady-state FE/limit, RFE/limit")
for sj in (0.0, 0.1e-6, 1e-6, 3e-6):
    row = []
    for name, (run, _, _) in DESIGNS.items():
        def sig(f, sj=sj):
            t = np.arange(int(S.SS_DURATION * FS)) / FS
            j = np.random.default_rng(99).standard_normal(len(t)) * sj
            x = np.cos(2 * np.pi * f * (t + j) + S.PHASE)
            return t, x, np.full_like(t, f), np.zeros_like(t), np.ones_like(t, bool)
        fe, re = steady_worst(run, sig)
        row.append(f"{name} {fe / 0.005:4.2f}/{re / 0.4:4.2f}")
    print(f"  {sj * 1e6:>4.1f} us   " + "   ".join(row), flush=True)

print("\n(c) counter misalignment with the reporting grid: latency f/ROCOF (ms), limit 40")
for d in (0, 1, 8, 32):
    row = []
    for name, (run, k0, proc) in DESIGNS.items():
        x = q(S.steady(51.9, 3.0)[1])
        (tf, _), (tr, _) = run(x, k0=(k0 + d) % I.N)
        la, lb = C.latency_direct(tf, I.LAST_AVAIL["f"], tr, I.LAST_AVAIL["r"], proc=proc)
        row.append(f"{name} {la * 1e3:4.1f}/{lb * 1e3:4.1f}")
    print(f"  {d:>3} samples ({d / FS * 1e3:4.2f} ms)   " + "   ".join(row), flush=True)
