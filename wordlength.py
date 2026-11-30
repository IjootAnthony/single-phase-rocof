"""
Experiment 4: smallest internal word lengths that keep each integer model
within the P-class limits (ADC B bits, 0.001 p.u. noise). Prints the worst
margin (largest error / limit over all P tests); <= 1 passes.

Usage: python wordlength.py [B]
"""
import sys, itertools
import numpy as np
import evaluate as V
import int_models as I
from signals import quantise, F0

B = int(sys.argv[1]) if len(sys.argv) > 1 else 12
NOISE = 0.001


def margin(est):
    rng = np.random.default_rng(B)
    res = V.run({"e": est}, "P", lambda x: quantise(x, B, noise_rms=NOISE, rng=rng))["e"]
    m = 0.0
    for t, (lf, lr) in V.LIMITS["P"].items():
        if t in res:
            if lf: m = max(m, res[t][0] / lf)
            if lr: m = max(m, res[t][1] / lr)
    return m


def fll_delay(p, shift):
    from signals import ramp
    t, x, f_ref, _, valid = ramp(0.5, F0 - 1, F0 + 1, pre=2.0)
    (tf, f), _ = I.run_fll(quantise(x, B), shift, p, delay=0.0)
    lag = np.interp(tf, t, f_ref) - f
    m = (tf > t[valid][0] + 0.5) & (tf < t[valid][-1] - 0.2)
    return float(np.median(lag[m]) / 0.5)


print(f"B = {B}, noise {NOISE} p.u.; margin = worst error / limit (P class)")
for G, F in itertools.product((0, 2, 4), (6, 8, 10)):
    p = I.ZCParams(G=G, F=F)
    print(f"zc     G={G} F={F:<3}  margin {margin(lambda q, p=p: I.run_zc(q, p)):.3f}", flush=True)
for L, T, IT in [(8, 16, 12), (10, 16, 14), (10, 20, 16), (12, 20, 16), (12, 24, 20)]:
    p = I.PhasorParams(L=L, T=T, ITER=IT)
    print(f"phasor L={L} T={T} IT={IT:<3} margin {margin(lambda q, p=p: I.run_phasor(q, p)):.3f}", flush=True)
for A, C, R in [(15, 24, 16), (16, 24, 16), (16, 28, 20), (17, 26, 18)]:
    p = I.FLLParams(A=A, C=C, R=R)
    sh = A - B + 1
    I.FLL_INT_DELAY = fll_delay(p, sh)
    print(f"fll    A={A} C={C} R={R:<3} margin {margin(lambda q, p=p, sh=sh: I.run_fll(q, sh, p)):.3f}", flush=True)
