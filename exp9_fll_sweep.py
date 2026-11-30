"""
Exp 9: can the SOGI-FLL meet P-class timing with other settings? Loop gain
gamma and output averaging (one or two cycles), float, 12-bit ADC at 63 dB,
3-cycle ROCOF fit held between reports. Latency = structural (float) + the
2.1 ms processing time of the FLL hardware.
"""
import sys

import numpy as np

import compliance as C
import estimators as E
import evaluate as V
import signals as S

c = S.TESTS["P"]
for gamma in [float(g) for g in sys.argv[1].split(",")]:
    for avg in (1, 2):
        D = E.calibrate_fll(gamma=gamma, avg_cycles=avg)
        raw = lambda x, g=gamma, a=avg, D=D: E.fll(x, gamma=g, avg_cycles=a, delay=D, rocof_cycles=3)
        noisy = C.hold_rocof(lambda x, raw=raw: raw(S.quantise(x, 12, noise_rms=0.0005, rng=np.random.default_rng(12))))
        res = V.run({"f": noisy}, "P")["f"]
        w = {t: max(res[t][0] / lf, res[t][1] / lr) for t, (lf, lr) in V.LIMITS["P"].items() if t in res}
        t = max(w, key=w.get)
        ra, rb = C.response_times(noisy, "P")
        la, lb = C.latency(C.hold_rocof(raw))
        la, lb = la + 13.62 / S.FS, lb + 13.62 / S.FS
        ok = w[t] <= 1 and ra <= 0.09 and rb <= 0.12 and max(la, lb) <= 0.04
        print(f"gamma={gamma:<5.0f} avg={avg}  loop delay {D*1e3:5.1f} ms  worst {w[t]:.2f} ({t})  "
              f"resp {ra*1e3:.0f}/{rb*1e3:.0f}  lat {la*1e3:.1f}/{lb*1e3:.1f}  {'PASS' if ok else 'fail'}", flush=True)
