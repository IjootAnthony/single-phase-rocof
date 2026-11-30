"""
Exp 6: integer models (the hardware's bit-exact specification) against the
full IEC/IEEE 60255-118-1:2018 test set, versus ADC bits, with 0.001 p.u.
white noise before the ADC. ROCOF is held between estimates (output
register); frequency reports interpolate the time-tagged estimates.

P class: 3-cycle ROCOF fit.  M class: 10-cycle ROCOF fit.

Usage: python exp6_int_full.py P|M B[,B...] [zc,phasor,fll]
"""
import sys

import numpy as np

import compliance as C
import evaluate as V
import int_models as I
import signals as S
from signals import F0, quantise

cls = sys.argv[1]
Bs = [int(b) for b in sys.argv[2].split(",")]
names = sys.argv[3].split(",") if len(sys.argv) > 3 else ["zc", "phasor", "phasorh", "fll"]
# hardware processing time after the completing sample (hw/proc_delay.py)
PROC = {"zc": 52 / S.FS, "phasor": 15 / S.FS, "phasorh": 17 / S.FS, "phasor1": 17 / S.FS,
        "fll": 13.62 / S.FS}
NOISE = float(__import__("os").environ.get("NOISE", 0.001))
FLL_A = 15
I.ROCOF_W = 3 if cls == "P" else 10


def calibrate_fll_int(B):
    t, x, f_ref, _, valid = S.ramp(0.5, F0 - 1, F0 + 1, pre=2.0)
    (tf, f), _ = I.run_fll(quantise(x, B), FLL_A - B + 1, I.FLLParams(A=FLL_A), delay=0.0)
    lag = np.interp(tf, t, f_ref) - f
    m = (tf > t[valid][0] + 0.5) & (tf < t[valid][-1] - 0.2)
    return float(np.median(lag[m]) / 0.5)


c = S.TESTS[cls]
for B in Bs:
    I.FLL_INT_DELAY = calibrate_fll_int(B)
    raw = {"zc": lambda x: I.run_zc(x, I.ZCParams(G=2, F=8)),
           "phasor": lambda x: I.run_phasor(x, I.PhasorParams(L=10, T=16, ITER=14)),
           "phasorh": lambda x: I.run_phasor_half(x, I.PhasorHalfParams()),
           "phasor1": lambda x: I.run_phasor1(x, I.Phasor1Params()),
           "fll": lambda x, B=B: I.run_fll(x, FLL_A - B + 1, I.FLLParams(A=FLL_A, C=24, R=16))}
    # noise seeded per call: identical inputs give identical reports (needed by
    # the latency search)
    ests = {k: C.hold_rocof(lambda x, f=raw[k], B=B: f(quantise(x, B, noise_rms=NOISE,
                                                                rng=np.random.default_rng(B))))
            for k in names}
    res = V.run(ests, cls)
    for k, row in res.items():
        acc_ok = all((lf is None or row[t][0] <= lf) and (lr is None or row[t][1] <= lr)
                     for t, (lf, lr) in V.LIMITS[cls].items() if t in row and t != "oob")
        ra, rb = C.response_times(ests[k], cls)
        # latency: availability minus time tag over all tag/report alignments
        qx = quantise(S.steady(51.9, 3.0)[1], B, noise_rms=NOISE, rng=np.random.default_rng(B))
        (tf_, _), (tr_, _) = raw[k](qx)
        la, lb = C.latency_direct(tf_, I.LAST_AVAIL["f"], tr_, I.LAST_AVAIL["r"], proc=PROC[k])
        tim_ok = ra <= c["step_resp"][0] and rb <= c["step_resp"][1] and max(la, lb) <= c["latency"]
        cells = "  ".join(f"{t} {row[t][0]*1e3:.2f}/{row[t][1]:.3f}" for t in row)
        print(f"{cls} B={B:<3}{k:<7}{cells}  | resp {ra*1e3:.0f}/{rb*1e3:.0f} ms  lat {la*1e3:.1f}/{lb*1e3:.1f} ms (incl. processing)"
              f"  | accuracy {'PASS' if acc_ok else 'fail'} (excl. oob)  timing {'PASS' if tim_ok else 'fail'}",
              flush=True)
