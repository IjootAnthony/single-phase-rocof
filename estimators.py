"""
Floating-point frequency and ROCOF estimators for a single-phase voltage.

Each estimator takes samples x (float or int, any scale) and returns two
time-tagged series (tags in seconds):
    (tf, f)       frequency estimates and the instants they describe
    (tr, rocof)   ROCOF estimates and the instants they describe
The tag is the centre of the data the estimate is computed from (or, for the
loop, the sample time minus its calibrated latency), as a PMU time-tags its
reports. evaluate.py reads both series at the reporting instants.

Estimators
  zc      zero-crossing timing with linear interpolation, optional low-pass
          pre-filter; frequency over C cycles, ROCOF by least squares over
          the last W cycle estimates
  phasor  quadrature demodulation at f0 and the 2-cycle triangular FIR of
          the P-class reference model (Annex D of the standard); frequency
          and ROCOF from first and second differences of the phasor angle,
          taken one nominal cycle apart
  ipdft   Hann-windowed DFT over C cycles, two-point interpolation of the
          largest bin, evaluated once per report
  fll     second-order generalised integrator with frequency-locked loop
          (SOGI-FLL), output averaged over one nominal cycle
"""
import numpy as np
from scipy.signal import butter, lfilter

from signals import F0, FS, FR

N = int(round(FS / F0))      # samples per nominal cycle (128)


def _lowpass(x, fc, order=2):
    b, a = butter(order, fc, fs=FS)
    return lfilter(b, a, x)


def _group_delay_50(fc, order=2):
    """Group delay of the Butterworth pre-filter at f0 (s)."""
    from scipy.signal import group_delay
    b, a = butter(order, fc, fs=FS)
    _, gd = group_delay((b, a), w=[F0], fs=FS)
    return gd[0] / FS


def _lsq_slope(t, y, w):
    """Least-squares slope of y(t) over sliding windows of w points; tags at
    the window centres."""
    out_t, out_s = [], []
    for i in range(w - 1, len(t)):
        tt, yy = t[i - w + 1:i + 1], y[i - w + 1:i + 1]
        tc = tt.mean()
        out_s.append(np.sum((tt - tc) * (yy - yy.mean())) / np.sum((tt - tc) ** 2))
        out_t.append(tc)
    return np.array(out_t), np.array(out_s)


# ---------------------------------------------------------------- zero crossing
def zc(x, cycles=2, rocof_cycles=10, prefilter=150.0):
    x = np.asarray(x, float)
    shift = 0.0
    if prefilter:
        x = _lowpass(x, prefilter)
        shift = _group_delay_50(prefilter)
    s = np.flatnonzero((x[:-1] < 0) & (x[1:] >= 0))
    tc = (s + x[s] / (x[s] - x[s + 1])) / FS - shift
    C = cycles
    f = C / (tc[C:] - tc[:-C])
    tf = (tc[C:] + tc[:-C]) / 2
    tr, r = _lsq_slope(tf, f, rocof_cycles)
    return (tf, f), (tr, r)


# ------------------------------------------------------- phasor (P-class filter)
def phasor(x, d=None):
    x = np.asarray(x, float)
    n = np.arange(len(x))
    w0 = 2 * np.pi * F0 / FS
    i = x * np.cos(w0 * n)
    q = -x * np.sin(w0 * n)
    # P-class reference filter: triangular weights over 2 cycles (2N-1 taps)
    k = np.arange(-(N - 1), N)
    h = 1 - np.abs(k) / N
    h /= h.sum()
    I = np.convolve(i, h, mode="valid")
    Q = np.convolve(q, h, mode="valid")
    ang = np.unwrap(np.arctan2(Q, I))
    tc = (np.arange(len(ang)) + (N - 1)) / FS       # filter centre
    # frequency: angle difference over d samples. One nominal cycle (default)
    # or half a cycle both cancel the 2f ripple of a single-phase input at
    # nominal frequency (its period is half a cycle).
    d = N if d is None else d
    f = F0 + (ang[2 * d:] - ang[:-2 * d]) / (2 * np.pi * 2 * d / FS)
    tf = tc[d:-d]
    r = (f[2 * d:] - f[:-2 * d]) / (2 * d / FS)
    tr = tf[d:-d]
    return (tf, f), (tr, r)


# ------------------------------------------------------------------- IpDFT
def _hann_kernel(nu, Nw):
    """DFT of the periodic Hann window at fractional bin offset nu (complex,
    normalised so that W(0) = 0.5 * Nw)."""
    def D(v):
        v = np.asarray(v, float)
        out = np.empty_like(v, dtype=complex)
        small = np.abs(np.sin(np.pi * v / Nw)) < 1e-12
        vv = np.where(small, 1.0, v)
        out = np.exp(-1j * np.pi * vv * (Nw - 1) / Nw) * np.sin(np.pi * vv) / np.sin(np.pi * vv / Nw)
        return np.where(small, Nw, out)
    return 0.5 * D(nu) - 0.25 * D(nu - 1) - 0.25 * D(nu + 1)


def _ip_hann(Xm, k):
    """Two-point Hann interpolation around peak bin k (Xm: magnitudes at
    k-1, k, k+1). Returns fractional offset delta."""
    left, a, right = Xm
    if right >= left:
        al = right / a
        return (2 * al - 1) / (al + 1)
    al = left / a
    return -(2 * al - 1) / (al + 1)


def ipdft(x, cycles=3, enhanced=True, iterations=1):
    """Hann IpDFT; enhanced=True subtracts the spectral image of the negative
    frequency component (e-IpDFT, Romano and Paolone, 2014)."""
    x = np.asarray(x, float)
    Nw = cycles * N
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(Nw) / Nw)
    hop = int(round(FS / FR))
    n = np.arange(Nw)
    k0 = cycles
    ks = np.arange(k0 - 2, k0 + 3)
    E = np.exp(-2j * np.pi * np.outer(ks, n) / Nw)
    tf, f = [], []
    # place window centres on the reporting instants (to half a sample)
    first = (-((Nw - 1) // 2)) % hop
    for start in range(first, len(x) - Nw + 1, hop):
        X = E @ (x[start:start + Nw] * win)          # bins k0-2 .. k0+2
        Xc = X.copy()
        for it in range(1 + (iterations if enhanced else 0)):
            mag = np.abs(Xc)
            i = 1 + int(np.argmax(mag[1:4]))          # peak among k0-1..k0+1
            km = ks[i]
            delta = _ip_hann(mag[i - 1:i + 2], km)
            nu = km + delta
            if not enhanced or it == iterations:
                break
            # amplitude and phase of the positive component, then remove the
            # image at -nu from all bins
            W = _hann_kernel(ks[i] - nu, Nw)
            A = X[i] / W
            image = np.conj(A) * _hann_kernel(ks + nu, Nw)
            Xc = X - image
        f.append(nu * FS / Nw)
        tf.append((start + (Nw - 1) / 2) / FS)
    tf, f = np.array(tf), np.array(f)
    r = (f[2:] - f[:-2]) * FR / 2
    tr = tf[1:-1]
    return (tf, f), (tr, r)


# --------------------------------------------------------------------- SOGI-FLL
FLL_DELAY = None   # calibrated latency (s), set by calibrate_fll()


def fll(x, k=np.sqrt(2), gamma=46.0, scale=None, delay=None, rocof_cycles=10, avg_cycles=2):
    """SOGI-FLL with normalised FLL gain (Rodriguez et al., 2006).

    Integrators: forward Euler for v', then backward (uses the new v') for
    qv', which keeps the discrete SOGI stable at w Ts ~ 0.05.
    """
    x = np.asarray(x, float)
    if scale is None:
        scale = np.sqrt(2) * np.sqrt(np.mean(x[: 4 * N] ** 2)) or 1.0
    v = x / scale
    Ts = 1 / FS
    w = 2 * np.pi * F0
    v1 = v2 = 0.0
    out = np.empty(len(v))
    for n_, vn in enumerate(v):
        e = vn - v1
        v1 += Ts * w * (k * e - v2)
        v2 += Ts * w * v1
        w += -Ts * gamma * e * v2 * w / (v1 * v1 + v2 * v2 + 1e-9)
        # the discrete oscillator (forward then backward Euler) resonates at
        # theta = 2 asin(w Ts / 2) rad/sample, so map w to the true frequency
        out[n_] = np.arcsin(w * Ts / 2) / (np.pi * Ts)
    # triangular average over two nominal cycles (two cascaded one-cycle
    # moving averages) to remove the 2f ripple
    fa = np.convolve(out, np.ones(N) / N, mode="valid")
    if avg_cycles == 2:
        fa = np.convolve(fa, np.ones(N) / N, mode="valid")
    D = FLL_DELAY if delay is None else delay
    L = avg_cycles * (N - 1) + 1                     # averaging window length
    tf = (np.arange(len(fa)) + L - 1) / FS - (L - 1) / 2 / FS - (D or 0.0)
    # ROCOF: least squares over the last `rocof_cycles` cycle-averaged outputs
    dec = fa[::N]
    td = tf[::N]
    tr, r = _lsq_slope(td, dec, rocof_cycles)
    return (tf, fa), (tr, r)


def calibrate_fll(rate=0.5, **kw):
    """Find the loop latency from a slow ramp (rate differs from the test
    ramps), so that frequency tags describe the right instant."""
    from signals import ramp
    t, x, f_ref, _, valid = ramp(rate, F0 - 1, F0 + 1, pre=2.0)
    (tf, f), _ = fll(x, delay=0.0, **kw)
    lag = np.interp(tf, t, f_ref) - f
    m = (tf > t[valid][0] + 0.5) & (tf < t[valid][-1] - 0.2)
    return float(np.median(lag[m]) / rate)


ESTIMATORS = {"zc": zc, "phasor": phasor, "ipdft": ipdft, "fll": fll}


# ---------------------------------------------- phasor design space (Exp 8)
def phasor_ds(x, win="tri2", Df=N // 2, Dr=N):
    """Phasor estimator with a choice of filter window and baselines.

    win  'tri2': two-cycle triangle (P-class reference filter, 2N-1 taps)
         'tri1': one-cycle triangle (two half-cycle boxcars, N-1 taps)
         'box1': one-cycle boxcar (N taps)
    Df   frequency baseline in samples: f = f0 + (theta(n) - theta(n-Df)) / (2 pi Df Ts)
    Dr   ROCOF baseline in samples:     r = (f(n) - f(n-Dr)) / (Dr Ts)
    Tags are the centres of the data used."""
    x = np.asarray(x, float)
    n = np.arange(len(x))
    w0 = 2 * np.pi * F0 / FS
    i, q = x * np.cos(w0 * n), -x * np.sin(w0 * n)
    if win == "tri2":
        h = 1 - np.abs(np.arange(-(N - 1), N)) / N
    elif win == "tri1":
        h = np.convolve(np.ones(N // 2), np.ones(N // 2))
    elif win == "box1":
        h = np.ones(N)
    else:
        raise ValueError(win)
    h = h / h.sum()
    I = np.convolve(i, h, mode="valid")
    Q = np.convolve(q, h, mode="valid")
    ang = np.unwrap(np.arctan2(Q, I))
    tc = (np.arange(len(ang)) + (len(h) - 1) / 2) / FS
    f = F0 + (ang[Df:] - ang[:-Df]) / (2 * np.pi * Df / FS)
    tf = tc[Df:] - Df / 2 / FS
    r = (f[Dr:] - f[:-Dr]) / (Dr / FS)
    tr = tf[Dr:] - Dr / 2 / FS
    return (tf, f), (tr, r)
