"""
Exp 11: sensitivity to a DC offset at the ADC input (integer models, 12 bits,
63 dB SNR, P-class accuracy tests). A DC offset demodulates to a component at
f0, which puts a ripple at the line frequency on the phasor angle; a baseline
of a whole cycle cancels it at nominal frequency, a half-cycle baseline does
not. Output: worst error / limit and the test where it occurs.

Usage: python exp11_dc_offset.py design[,design] offset[,offset]
"""
import sys

import numpy as np

import compliance as C
import evaluate as V
import int_models as I
import signals as S
from signals import quantise

I.ROCOF_W = 3
names = sys.argv[1].split(",")
offsets = [float(v) for v in sys.argv[2].split(",")]
B, NOISE, FLL_A = 12, 0.0005, 15
raw = {"zc": lambda x: I.run_zc(x, I.ZCParams(G=2, F=8)),
       "phasor": lambda x: I.run_phasor(x, I.PhasorParams(L=10, T=16, ITER=14)),
       "phasorh": lambda x: I.run_phasor_half(x, I.PhasorHalfParams()),
       "phasor1": lambda x: I.run_phasor1(x, I.Phasor1Params()),
       "phasor1_nodcb": lambda x: I.run_phasor1(x, I.Phasor1Params(DCB=0)),
       "phasor1_dcb8": lambda x: I.run_phasor1(x, I.Phasor1Params(DCB=8)),
       "phasor1_dcb10": lambda x: I.run_phasor1(x, I.Phasor1Params(DCB=10)),
       "fll": lambda x: I.run_fll(x, FLL_A - B + 1, I.FLLParams(A=FLL_A, C=24, R=16))}
I.FLL_INT_DELAY = 0.02006
for dc in offsets:
    ests = {k: C.hold_rocof(lambda x, f=raw[k], dc=dc: f(
        quantise(x + dc, B, noise_rms=NOISE, rng=np.random.default_rng(B)))) for k in names}
    res = V.run(ests, "P")
    for k, row in res.items():
        w = {t: max(row[t][0] / lf, row[t][1] / lr) for t, (lf, lr) in V.LIMITS["P"].items() if t in row}
        t = max(w, key=w.get)
        print(f"dc={dc*100:.1f}%  {k:<8} worst {w[t]:.2f} ({t})  FE {row[t][0]*1e3:.2f} mHz  RFE {row[t][1]:.3f} Hz/s",
              flush=True)
