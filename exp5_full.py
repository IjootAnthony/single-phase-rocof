"""
Exp 5: full IEC/IEEE 60255-118-1:2018 check (float estimators, ideal input).

Accuracy (Tables 3, 5, 7): steady state, harmonics, out-of-band (M),
amplitude and phase modulation (fm 0.1 Hz to the class maximum in 0.2 Hz
steps, >= 5 s or two modulation periods), frequency ramps with the
class-specific exclusion interval.
Timing (Tables 9, 10): step response time and reporting latency.

Usage: python exp5_full.py [variant,...]
"""
import sys

import numpy as np

import compliance as C
import evaluate as V
import signals as S

if __name__ == "__main__":
    est = C.variants()
    if len(sys.argv) > 1:
        est = {k: v for k, v in est.items() if k in sys.argv[1].split(",")}
    lat = {k: C.latency(f) for k, f in est.items()}
    for cls in ("P", "M"):
        res = V.run(est, cls)
        V.print_table(res, cls)
        c = S.TESTS[cls]
        rf, rr = c["step_resp"]
        print(f"Timing, class {cls}: step response (limit f {rf*1e3:.0f} ms, ROCOF {rr*1e3:.0f} ms), "
              f"latency (limit {c['latency']*1e3:.0f} ms)")
        for k, f in est.items():
            a, b = C.response_times(f, cls)
            la, lb = lat[k]
            v = lambda val, lim: "ok" if val <= lim + 1e-9 else "FAIL"
            print(f"  {k:<10} resp f {a*1e3:6.1f} {v(a, rf):<4} ROCOF {b*1e3:6.1f} {v(b, rr):<4}"
                  f" | latency f {la*1e3:6.1f} {v(la, c['latency']):<4} ROCOF {lb*1e3:6.1f} {v(lb, c['latency'])}",
                  flush=True)
        print()
