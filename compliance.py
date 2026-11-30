"""
Step response time and reporting latency (IEC/IEEE 60255-118-1:2018,
5.2.3, 5.2.5, 6.6, 6.7, Tables 9 and 10).

Response time: amplitude steps of +-10 % and phase steps of +-10 degrees.
The FE (RFE) series leaves the steady-state limit (0.005 Hz; 0.4 Hz/s P,
0.1 Hz/s M) and re-enters it; the response time is the interval between the
two. Reports come only every 1/Fs, so the step is repeated at OFFSETS
evenly spaced positions inside one reporting interval and the reports are
merged on a common time axis relative to the step (equivalent-time
sampling, Annex C).

Latency: the delay from a report's time tag to the moment the last input
sample it depends on has arrived. Found exactly by perturbing the input
from sample n onward and searching for the smallest n that leaves the
report unchanged. Processing time in hardware is added separately.

Usage: python compliance.py
"""
import numpy as np

import estimators as E
import signals as S
from evaluate import report
from signals import F0, FR, FS

OFFSETS = 10
T_STEP = 1.5
STEPS = [("amp", +0.1), ("amp", -0.1), ("phase", +np.pi / 18), ("phase", -np.pi / 18)]


def response_times(est, cls):
    """Worst response time over the four steps, (frequency, ROCOF), s.
    np.inf if the estimate does not settle inside the limit before the step
    (steady-state error above the limit) or does not return to it."""
    c = S.TESTS[cls]
    lim = (0.005, c["rfe_ss"])
    worst = [0.0, 0.0]
    for kind, size in STEPS:
        taus, errs = [], [[], []]
        for o in range(OFFSETS):
            ts = T_STEP + o / (FR * OFFSETS)
            t, x, *_ = S.step(kind, size, duration=T_STEP + 1.5, t_step=ts)
            series = est(x)
            lo = max(series[0][0][0], series[1][0][0])
            hi = min(series[0][0][-1], series[1][0][-1])
            tk = np.arange(np.ceil(max(ts - 0.5, lo) * FR), np.floor(hi * FR) + 1) / FR
            taus.append(tk - ts)
            errs[0].append(np.abs(report(tk, *series[0]) - F0))
            errs[1].append(np.abs(report(tk, *series[1])))
        tau = np.concatenate(taus)
        order = np.argsort(tau)
        tau = tau[order]
        for q in (0, 1):
            e = np.concatenate(errs[q])[order]
            bad = e > lim[q]
            if bad[tau < -0.4].any():          # not settled well before the step
                worst[q] = np.inf
                continue
            if not bad.any():
                continue
            i0, i1 = np.flatnonzero(bad)[[0, -1]]
            if i1 == len(tau) - 1:
                worst[q] = np.inf
                continue
            worst[q] = max(worst[q], tau[i1 + 1] - tau[i0])
    return tuple(worst)


def latency(est, reports=30, f=51.9):
    """Worst latency over `reports` consecutive reports, (frequency, ROCOF), s.
    At 51.9 Hz the estimate tags drift through every alignment with the
    reporting grid within 27 reports. Note: input perturbations whose effect
    is below the output resolution go undetected, so for quantised models
    use latency_direct."""
    rng = np.random.default_rng(3)
    t, x, *_ = S.steady(f, 3.0)
    x = x + 0.002 * rng.standard_normal(len(x))
    pert = 0.05 * rng.standard_normal(len(x))
    base = est(x)
    out = [0.0, 0.0]
    for j in range(reports):
        tk = 1.5 + j / FR
        for q in (0, 1):
            v0 = report(tk, *base[q])[0]
            # perturbing from lo changes the report; from hi (end of data) it cannot
            lo, hi = int((tk - 0.8) * FS), len(x)
            y = x.copy()
            y[lo:] += pert[lo:]
            assert report(tk, *est(y)[q])[0] != v0
            while hi - lo > 1:
                mid = (lo + hi) // 2
                y = x.copy()
                y[mid:] += pert[mid:]
                if report(tk, *est(y)[q])[0] == v0:
                    hi = mid
                else:
                    lo = mid
            out[q] = max(out[q], (hi - 1) / FS - tk)
    return tuple(out)


def hold_rocof(est):
    """Report ROCOF as the latest estimate tagged at or before the reporting
    instant (zero-order hold), as an output register does."""
    def f(x):
        (tf, fv), (tr, r) = est(x)
        tt = np.arange(np.ceil(tr[0] * FS), np.floor(tr[-1] * FS) + 1) / FS
        idx = np.searchsorted(tr, tt, side="right") - 1
        return (tf, fv), (tt, r[idx])
    return f


def latency_direct(tf, af, tr, ar, proc=0.0, t0=1.0, reports=60):
    """Latency as defined in 5.2.5: availability time of each report minus its
    time tag. A frequency report at tk interpolates between the estimates
    tagged around tk, so it is available when the first estimate tagged at or
    after tk (within one sample) is; a held ROCOF report uses the latest
    estimate tagged at or before tk. af, ar: completion times of the estimates;
    proc: hardware processing time added to each."""
    out = [0.0, 0.0]
    for j in range(reports):
        tk = t0 + j / FR
        i = np.searchsorted(tf, tk - 1.0 / FS)
        out[0] = max(out[0], af[i] + proc - tk)
        i = np.searchsorted(tr, tk + 1.0 / FS, side="right") - 1
        out[1] = max(out[1], ar[i] + proc - tk)
    return tuple(out)


def variants():
    E.FLL_DELAY = E.calibrate_fll()
    return {
        "zc": lambda x: E.zc(x),
        "zc-short": lambda x: E.zc(x, rocof_cycles=3),
        "zc-2": lambda x: E.zc(x, rocof_cycles=2),
        "phasor": E.phasor,
        "ipdft": E.ipdft,
        "fll": lambda x: E.fll(x),
        "fll-short": lambda x: E.fll(x, rocof_cycles=3),
        "zc-short-hold": hold_rocof(lambda x: E.zc(x, rocof_cycles=3)),
        "phasor-hold": hold_rocof(E.phasor),
        "ipdft-hold": hold_rocof(E.ipdft),
        "fll-short-hold": hold_rocof(lambda x: E.fll(x, rocof_cycles=3)),
    }


if __name__ == "__main__":
    V = variants()
    print("Latency (ms), frequency / ROCOF; limits P %.0f, M %.0f"
          % (S.TESTS["P"]["latency"] * 1e3, S.TESTS["M"]["latency"] * 1e3))
    for name, est in V.items():
        lf, lr = latency(est)
        print(f"  {name:<10}{lf*1e3:7.1f}{lr*1e3:8.1f}", flush=True)
    for cls in ("P", "M"):
        rf, rr = S.TESTS[cls]["step_resp"]
        print(f"\nStep response time (ms), class {cls} limits: frequency {rf*1e3:.0f}, ROCOF {rr*1e3:.0f}")
        for name, est in V.items():
            a, b = response_times(est, cls)
            print(f"  {name:<10}{a*1e3:7.1f}{b*1e3:8.1f}", flush=True)
