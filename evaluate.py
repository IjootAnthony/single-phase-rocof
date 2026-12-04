"""
Evaluate frequency and ROCOF estimators on the standard's test types.

Reports are read at instants k / FR from each estimator's time-tagged series
(linear interpolation between tags). FE and RFE are the largest absolute
errors against the reference over the valid part of each test, after a
settling time at the start.

LIMITS: maximum FE (Hz) and RFE (Hz/s) per test and class, for a reporting
rate of 50 frames/s, from IEC/IEEE 60255-118-1:2018 Tables 3, 5 and 7.
None = no requirement.
"""
import numpy as np

import signals as S
from signals import F0, FR

LIMITS = {
    "P": {"steady": (0.005, 0.4), "harmonic": (0.005, 0.4), "oob": (None, None),
          "mod_amp": (0.06, 2.3), "mod_phase": (0.06, 2.3), "ramp": (0.01, 0.4)},
    "M": {"steady": (0.005, 0.1), "harmonic": (0.025, None), "oob": (0.01, None),
          "mod_amp": (0.3, 14.0), "mod_phase": (0.3, 14.0), "ramp": (0.01, 0.2)},
}
SETTLE = 0.6   # s ignored at the start of every test (filter fill, loop lock)


def report(tk, ts, vs):
    """Value reported at instants tk from a time-tagged series: the estimate
    whose tag is within one sample period of tk if there is one, otherwise
    linear interpolation between the neighbouring tags."""
    tk = np.atleast_1d(np.asarray(tk, float))
    out = np.interp(tk, ts, vs)
    j = np.clip(np.searchsorted(ts, tk), 1, len(ts) - 1)
    j = np.where(np.abs(ts[j - 1] - tk) < np.abs(ts[j] - tk), j - 1, j)
    hit = np.abs(ts[j] - tk) <= 1.0 / S.FS + 1e-12
    out[hit] = np.asarray(vs)[j[hit]]
    return out


def errors(est, sig, prep=lambda x: x):
    t, x, f_ref, r_ref, valid = sig
    (tf, f), (tr, r) = est(prep(x))
    tk = np.arange(np.ceil(max(tf[0], tr[0], SETTLE) * FR), np.floor(min(tf[-1], tr[-1]) * FR)) / FR
    ok = np.interp(tk, t, valid.astype(float)) > 0.999
    tk = tk[ok]
    if len(tk) == 0:
        return np.nan, np.nan
    fe = np.abs(report(tk, tf, f) - np.interp(tk, t, f_ref))
    re = np.abs(report(tk, tr, r) - np.interp(tk, t, r_ref))
    return fe.max(), re.max()


def suite(cls):
    """Test signals for one class: dict name -> list of signals."""
    c = S.TESTS[cls]
    out = {}
    # 0.1 Hz steps over the class range (41 points for P)
    nf = int(round(2 * c["f_range"] / 0.1)) + 1
    out["steady"] = [S.steady(F0 + d) for d in np.linspace(-c["f_range"], c["f_range"], nf)]
    out["harmonic"] = [S.harmonic(h, c["harm_level"]) for h in range(2, 51)]
    if cls == "M":
        # interharmonics just outside the passband (f0 +- FR/2) and further out
        out["oob"] = [S.interharmonic(fi, 0.10, f=F0 + df)
                      for fi in (10, 20, 24, 76, 80, 100)
                      for df in (-0.1 * FR / 2, 0.0, 0.1 * FR / 2)]
    # Table 4/5: fm from 0.1 Hz to the class maximum in steps of 0.2 Hz
    fms = np.append(np.arange(0.1, c["mod_fm_max"], 0.2), c["mod_fm_max"])
    out["mod_amp"] = [S.modulation(fm, kx=0.1, ka=0.0) for fm in fms]
    out["mod_phase"] = [S.modulation(fm, kx=0.0, ka=0.1) for fm in fms]
    ex = c["ramp_excl"]
    out["ramp"] = [S.ramp(+1.0, F0 - c["ramp_range"], F0 + c["ramp_range"], exclude=ex),
                   S.ramp(-1.0, F0 + c["ramp_range"], F0 - c["ramp_range"], exclude=ex)]
    return out


def run(estimators, cls, prep=lambda x: x):
    tests = suite(cls)
    res = {}
    for name, est in estimators.items():
        row = {}
        for test, sigs in tests.items():
            fe, re = zip(*(errors(est, s, prep) for s in sigs))
            row[test] = (np.nanmax(fe), np.nanmax(re))
        res[name] = row
    return res


def verdict(val, lim):
    return "-" if lim is None else ("ok" if val <= lim else "FAIL")


def print_table(res, cls):
    lim = LIMITS[cls]
    tests = list(next(iter(res.values())).keys())
    print(f"Class {cls}: max FE (mHz) / max RFE (Hz/s), verdict against limits")
    print(f"{'estimator':<9}" + "".join(f"{t:>22}" for t in tests))
    for name, row in res.items():
        cells = []
        for t in tests:
            fe, re = row[t]
            lf, lr = lim[t]
            cells.append(f"{fe*1e3:7.2f}{verdict(fe, lf):>5} {re:6.3f}{verdict(re, lr):>4}")
        print(f"{name:<9}" + "".join(f"{c:>22}" for c in cells))


if __name__ == "__main__":
    import estimators as E
    E.FLL_DELAY = E.calibrate_fll()
    print(f"FLL latency calibrated on a 0.5 Hz/s ramp: {E.FLL_DELAY*1e3:.1f} ms\n")
    for cls in ("P", "M"):
        print_table(run(E.ESTIMATORS, cls), cls)
        print()
