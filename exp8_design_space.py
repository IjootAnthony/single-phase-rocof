"""
Exp 8: phasor design space. Filter window x frequency baseline x ROCOF
baseline, each against the full P-class set (12-bit ADC, 63 dB SNR) and the
P-class timing limits. Latency is structural (float, no quantization; see
compliance.latency) plus the 2.7 ms processing time of the PH/2 hardware.

Usage: python exp8_design_space.py win[,win] > results/exp8_<...>.txt
"""
import sys

import numpy as np

import compliance as C
import estimators as E
import evaluate as V
import signals as S

T_P = 17 / S.FS
N = E.N
wins = sys.argv[1].split(",") if len(sys.argv) > 1 else ["tri2", "tri1", "box1"]
B, NOISE = 12, 0.0005
c = S.TESTS["P"]
for win in wins:
    for Df in (N // 2, N, 2 * N):
        for Dr in (N, 2 * N):
            raw = lambda x, win=win, Df=Df, Dr=Dr: E.phasor_ds(x, win, Df, Dr)
            noisy = C.hold_rocof(lambda x, raw=raw: raw(
                S.quantise(x, B, noise_rms=NOISE, rng=np.random.default_rng(B))))
            res = V.run({"p": noisy}, "P")["p"]
            ratio = max(max(res[t][0] / lf if lf else 0, res[t][1] / lr if lr else 0)
                        for t, (lf, lr) in V.LIMITS["P"].items() if t in res)
            worst_t = max(res, key=lambda t: max(res[t][0] / V.LIMITS["P"][t][0], res[t][1] / V.LIMITS["P"][t][1]))
            ra, rb = C.response_times(noisy, "P")
            la, lb = C.latency(C.hold_rocof(raw))
            la, lb = la + T_P, lb + T_P
            ok = ratio <= 1 and ra <= c["step_resp"][0] and rb <= c["step_resp"][1] and max(la, lb) <= c["latency"]
            print(f"{win} Df={Df/N:.1f}cyc Dr={Dr/N:.1f}cyc  worst {ratio:.2f} ({worst_t})  "
                  f"resp {ra*1e3:.0f}/{rb*1e3:.0f} ms  lat {la*1e3:.1f}/{lb*1e3:.1f} ms  "
                  f"{'PASS' if ok else 'fail'}", flush=True)
