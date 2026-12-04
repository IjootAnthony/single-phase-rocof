"""
Test signals for frequency and ROCOF estimators, after the test types of
IEC/IEEE 60255-118-1:2018 (single-phase, f0 = 50 Hz).

Every generator returns (t, x, f_ref, rocof_ref, valid):
  t          sample times (s)
  x          samples (per-unit amplitude 1)
  f_ref      reference frequency at each sample time (Hz)
  rocof_ref  reference ROCOF at each sample time (Hz/s)
  valid      boolean mask of samples where errors are evaluated (transitions
             excluded where the standard excludes them)

Reference frequency and ROCOF follow the standard's definitions: for
x(t) = Xm cos(psi(t)), f(t) = psi'(t) / (2 pi) and ROCOF(t) = f'(t).

Test parameters live in TESTS so they can be checked against the standard
in one place.
"""
import numpy as np

F0 = 50.0          # nominal frequency (Hz)
FS = 6400.0        # sampling rate (Hz): 128 samples per nominal cycle
FR = 50.0          # reporting rate (frames/s)
PHASE = 0.0        # initial phase of the fundamental (rad); 0 as in the
                   # standard's reference signals (Clause 6, Annex C)
SS_DURATION = 5.6  # steady-state and harmonic tests: 0.6 s settling + 5 s
                   # measured (Clause 6.3: at least 5 s per condition)

# Test conditions (P and M class). Values follow the test types of
# IEC/IEEE 60255-118-1:2018; see LIMITS in evaluate.py for the error limits.
TESTS = {
    # ramp_excl: Table 7, larger of 2/Fs or 2/f0 (P), 7/Fs or 7/f0 (M)
    # step_resp: Table 9 response time limits (frequency, ROCOF), s
    # latency:   Table 10, larger of 2/Fs or 2/f0 (P), 7/Fs or 7/f0 (M)
    "P": dict(f_range=2.0, harm_level=0.01, mod_fm_max=2.0, ramp_range=2.0,
              ramp_excl=max(2 / FR, 2 / F0), step_resp=(4.5 / F0, 6 / F0),
              latency=max(2 / FR, 2 / F0), rfe_ss=0.4),
    "M": dict(f_range=5.0, harm_level=0.10, mod_fm_max=5.0, ramp_range=5.0,
              ramp_excl=max(7 / FR, 7 / F0), step_resp=(max(14 / FR, 14 / F0),) * 2,
              latency=max(7 / FR, 7 / F0), rfe_ss=0.1),
}


def _time(duration):
    return np.arange(int(round(duration * FS))) / FS


def steady(f, duration=None, phase=None):
    duration = SS_DURATION if duration is None else duration
    phase = PHASE if phase is None else phase
    t = _time(duration)
    x = np.cos(2 * np.pi * f * t + phase)
    return t, x, np.full_like(t, f), np.zeros_like(t), np.ones_like(t, bool)


def harmonic(h, level, duration=None, f=F0, phase=None, hphase=0.0):
    """Fundamental plus harmonic h; with phase = hphase = 0 this is the
    standard's phase-A signal Xm cos(w0 t) + Xm kx cos(h w0 t)."""
    duration = SS_DURATION if duration is None else duration
    phase = PHASE if phase is None else phase
    t = _time(duration)
    x = np.cos(2 * np.pi * f * t + phase) + level * np.cos(2 * np.pi * h * f * t + hphase)
    return t, x, np.full_like(t, f), np.zeros_like(t), np.ones_like(t, bool)


def interharmonic(fi, level=0.10, f=F0, duration=2.0, phase=0.3):
    """Out-of-band interference: one interharmonic of `level` p.u. at fi."""
    t = _time(duration)
    x = np.cos(2 * np.pi * f * t + phase) + level * np.cos(2 * np.pi * fi * t)
    return t, x, np.full_like(t, f), np.zeros_like(t), np.ones_like(t, bool)


def modulation(fm, kx=0.1, ka=0.1, duration=None, f=F0, lead=0.6):
    """Amplitude (kx) and/or phase (ka rad) modulation at fm Hz, Eq. (25).

    The standard tests kx = 0.1, ka = 0 and kx = 0, ka = 0.1 separately and
    measures over at least 5 s or two modulation periods, whichever is
    greater; `lead` s are added in front for settling.

    x = (1 + kx cos(wm t)) cos(w0 t + ka cos(wm t - pi))
    f(t) = f0 + ka fm sin(wm t),  ROCOF(t) = ka fm wm cos(wm t)   (with the -pi)
    """
    if duration is None:
        duration = lead + max(5.0, 2.0 / fm) + 0.1
    t = _time(duration)
    wm = 2 * np.pi * fm
    psi = 2 * np.pi * f * t + ka * np.cos(wm * t - np.pi)
    x = (1 + kx * np.cos(wm * t)) * np.cos(psi)
    f_ref = f + ka * fm * np.sin(wm * t)          # d/dt[ka cos(wm t - pi)]/(2pi)
    rocof_ref = ka * fm * wm * np.cos(wm * t)
    return t, x, f_ref, rocof_ref, np.ones_like(t, bool)


def ramp(rate, f_start, f_end, pre=1.0, post=1.0, exclude=0.0):
    """Linear frequency ramp at `rate` Hz/s from f_start to f_end.

    Held at f_start for `pre` s and at f_end for `post` s. Samples within
    `exclude` s of the ramp start and end are marked invalid (the standard
    excludes a window around the transitions)."""
    t_ramp = (f_end - f_start) / rate
    duration = pre + t_ramp + post
    t = _time(duration)
    tr = np.clip(t - pre, 0, t_ramp)
    f_ref = f_start + rate * tr
    # phase: exact integral of f_ref (piecewise quadratic, trapezoid is exact)
    psi = 2 * np.pi * np.concatenate([[0], np.cumsum((f_ref[1:] + f_ref[:-1]) / 2) / FS])
    x = np.cos(psi + PHASE)
    in_ramp = (t >= pre) & (t <= pre + t_ramp)
    rocof_ref = np.where(in_ramp, rate, 0.0)
    valid = in_ramp & (t >= pre + exclude) & (t <= pre + t_ramp - exclude)
    return t, x, f_ref, rocof_ref, valid


def step(kind, size, duration=2.0, t_step=1.0, f=F0):
    """Amplitude (kind='amp', size in p.u.) or phase (kind='phase', size in
    rad) step at t_step. Reference f and ROCOF are nominal and zero; the step
    is a transient, so the result of interest is the response time."""
    t = _time(duration)
    after = t >= t_step
    amp = np.where(after & (kind == "amp"), 1 + size, 1.0)
    ph = np.where(after & (kind == "phase"), size, 0.0)
    x = amp * np.cos(2 * np.pi * f * t + PHASE + ph)
    return t, x, np.full_like(t, f), np.zeros_like(t), np.ones_like(t, bool)


def quantise(x, bits, full_scale=1.25, noise_rms=0.0, rng=None):
    """ADC model: optional additive white noise, then a `bits`-bit mid-tread
    quantiser with range +-full_scale (p.u.). Returns integers."""
    if noise_rms and rng is not None:
        x = x + noise_rms * rng.standard_normal(len(x))
    top = 1 << (bits - 1)
    return np.clip(np.round(x / full_scale * top), -top, top - 1).astype(np.int64)
