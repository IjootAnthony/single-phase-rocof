"""
Exp 13: real recordings. 30 fault records from the RTE database (French
90 kV grid, 6400 Hz, 3.28 s each; data/rte_sample.npz from
tools/extract_rte.py), all three phase voltages, run through the integer
models at 12 bits with no added noise. Each signal is scaled to 1 p.u. by
its healthy peak (median per-cycle peak over the record).

Reference: float e-IpDFT over 10 cycles (200 ms) on the unquantised signal;
reference ROCOF is its slope over +-100 ms.

Quiet reports: no amplitude disturbance (per-cycle peak off by more than 3 %
of healthy, or a cycle-to-cycle change above 1 %) on any phase of the record
within [-350, +250] ms of the report (covers the reference window), and at least 0.6 s into the record.
  quiet: max and 99th percentile |FE| (mHz), max |RFE| (Hz/s)
Events: for each disturbance, the time after it ends until FE and RFE are
within the P-class steady limits (5 mHz, 0.4 Hz/s) for 5 consecutive reports.

Usage: python exp13_rte.py > results/exp13_rte.txt
"""
import numpy as np

import compliance as C
import estimators as E
import evaluate as V
import int_models as I
import signals as S
from signals import FS, FR, quantise

B = 12
I.ROCOF_W = 3
N = I.N
FLL_A = 15


def calibrate_fll_int():
    t, x, f_ref, _, valid = S.ramp(0.5, S.F0 - 1, S.F0 + 1, pre=2.0)
    (tf, f), _ = I.run_fll(quantise(x, B), FLL_A - B + 1, I.FLLParams(A=FLL_A), delay=0.0)
    lag = np.interp(tf, t, f_ref) - f
    m = (tf > t[valid][0] + 0.5) & (tf < t[valid][-1] - 0.2)
    return float(np.median(lag[m]) / 0.5)


I.FLL_INT_DELAY = calibrate_fll_int()
RAW = {"ZC": lambda x: I.run_zc(x, I.ZCParams(G=2, F=8)),
       "PH": lambda x: I.run_phasor(x, I.PhasorParams(L=10, T=16, ITER=14)),
       "FLL": lambda x: I.run_fll(x, FLL_A - B + 1, I.FLLParams(A=FLL_A, C=24, R=16)),
       "PH/2": lambda x: I.run_phasor_half(x, I.PhasorHalfParams()),
       "PH1": lambda x: I.run_phasor1(x, I.Phasor1Params())}
EST = {k: C.hold_rocof(f) for k, f in RAW.items()}


def envelope(x):
    n = len(x) // N * N
    pk = np.abs(x[:n]).reshape(-1, N).max(1)
    return pk


def disturbed_intervals(x):
    pk = envelope(x)
    h = np.median(pk)
    bad = (np.abs(pk - h) > 0.03 * h)
    bad[1:] |= np.abs(np.diff(pk)) > 0.01 * h
    t = np.arange(len(pk)) * N / FS
    out, i = [], 0
    while i < len(bad):
        if bad[i]:
            j = i
            while j + 1 < len(bad) and bad[j + 1]:
                j += 1
            out.append((t[i], t[j] + N / FS))
            i = j + 1
        else:
            i += 1
    return h, out


def merge(ivs):
    out = []
    for a, b in sorted(ivs):
        if out and a <= out[-1][1] + 0.05:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


v = np.load("data/rte_sample.npz")["v"]
stats = {k: {"fe": [], "re": [], "rec": []} for k in RAW}
n_sig = n_quiet = n_events = 0
for rec in range(v.shape[0]):
    info = [disturbed_intervals(v[rec, ph].astype(float)) for ph in range(3)]
    live = [ph for ph in range(3) if info[ph][0] >= 1000]   # skip dead phases
    # a fault on any phase disturbs all three (phase jumps on the healthy ones)
    dist = merge([iv for ph in live for iv in info[ph][1]])
    n_events += len([b for a, b in dist if 0.6 < b < len(v[rec, 0]) / FS - 0.8])
    for ph in live:
        raw = v[rec, ph].astype(float)
        h = info[ph][0]
        xpu = raw / h
        n_sig += 1
        (trf, fref), _ = E.ipdft(xpu, cycles=10)
        tk = np.arange(np.ceil(0.6 * FR), np.floor((len(xpu) / FS - 0.15) * FR)) / FR
        tk = tk[(tk >= trf[0] + 0.1) & (tk <= trf[-1] - 0.1)]
        fr_k = np.interp(tk, trf, fref)
        rr_k = (np.interp(tk + 0.1, trf, fref) - np.interp(tk - 0.1, trf, fref)) / 0.2
        quiet = np.ones(len(tk), bool)
        for a, b in dist:
            quiet &= ~((tk > a - 0.25) & (tk < b + 0.35))
        n_quiet += quiet.sum()
        ends = [b for a, b in dist if 0.6 < b < tk[-1] - 0.5]
        q = quantise(xpu, B)
        for k, est in EST.items():
            (tf, f), (tr, r) = est(q)
            fe = np.abs(V.report(tk, tf, f) - fr_k)
            re = np.abs(V.report(tk, tr, r) - rr_k)
            stats[k]["fe"].append(fe[quiet])
            stats[k]["re"].append(re[quiet])
            ok = (fe <= 0.005) & (re <= 0.4)
            for b in ends:
                # settling: first report after the disturbance ends from which
                # FE and RFE stay within the limits for 5 reports (100 ms)
                idx = np.where(tk >= b)[0]
                st = next((i for i in idx if i + 5 <= len(ok) and ok[i:i + 5].all()), None)
                stats[k]["rec"].append(np.nan if st is None else tk[st] - b)

print(f"signals {n_sig} (30 records x live phases), quiet reports {n_quiet}, "
      f"disturbances ending inside the record {n_events}")
print(f"{'design':<6} {'max|FE|':>9} {'p99|FE|':>9} {'max|RFE|':>9} {'p99|RFE|':>9}"
      f" {'recovery max':>13} {'median':>7}")
for k, s in stats.items():
    fe = np.concatenate(s["fe"]) * 1e3
    re = np.concatenate(s["re"])
    rc = np.array(s["rec"]) * 1e3
    unset = int(np.isnan(rc).sum()); rc = rc[~np.isnan(rc)]
    print(f"{k:<6} {fe.max():8.2f}m {np.percentile(fe, 99):8.2f}m {re.max():8.3f} "
          f"{np.percentile(re, 99):8.3f} {rc.max():11.0f}ms {np.median(rc):5.0f}ms  never {unset}", flush=True)
print("units: FE in mHz, RFE in Hz/s; limits 5 mHz, 0.4 Hz/s (P class steady state)")
