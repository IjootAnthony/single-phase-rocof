"""
Integer (fixed-point) models of the three hardware estimators.

These are the bit-level specifications that the Amaranth hardware must match
exactly. Every operation is on Python integers; `>>` floors, as an arithmetic
shift does. Each model consumes ADC samples (signed ints of B bits) and emits
one record per nominal cycle. The `run_*` wrappers convert the records into
time-tagged frequency and ROCOF series (seconds, Hz, Hz/s) for evaluate.py.

Shared output stage (all estimators): one frequency value per cycle, then
ROCOF as the least-squares slope over the last ROCOF_W values, assuming
nominal spacing 1/f0:
  ROCOF_W = 10: rocof = sum(w_j f_j) * f0 / 165, w_j = 2 j - 9 (M-class timing)
  ROCOF_W = 3:  rocof = (f_k - f_k-2) * f0 / 2 = 25 (f_k - f_k-2)  (P class)

Formats
  ZC     filter state with G guard bits; crossing time in 2^-F samples;
         frequency in 2^-FQ Hz.
  FLL    v1, v2 with A fractional bits (input scaled so amplitude ~ 2^A);
         c = w Ts with C fractional bits; frequency in 2^-FQ Hz.
  PHASOR LUT with L-bit coefficients; angle in 2^-T turns (T-bit wrap);
         frequency in 2^-FQ Hz.
"""
from dataclasses import dataclass

import numpy as np

from signals import F0, FS

N = int(round(FS / F0))          # 128 samples per nominal cycle
FSI = int(FS)
W10 = [2 * j - 9 for j in range(10)]


def _rs(v, s):
    """Rounding arithmetic right shift (round half up): (v + 2^(s-1)) >> s.
    Used in the FLL, where truncation bias detunes the oscillator."""
    return (v + (1 << (s - 1))) >> s if s > 0 else v


def _div(a, b):
    """Unsigned-style integer division as a serial divider computes it
    (floor for non-negative operands)."""
    return a // b


ROCOF_W = 10      # ROCOF fit length in cycles: 10 or 3


def _rocof(fq, FQ):
    """Least-squares ROCOF (in 2^-FQ Hz/s) from the last ROCOF_W frequencies
    (fq holds at least the last 10)."""
    if ROCOF_W == 3:
        return (fq[-1] - fq[-3]) * 25
    fq = fq[-10:]
    acc = sum(w * f for w, f in zip(W10, fq))
    # * f0 / 165 with f0 = 50: * 10 / 33. Implemented as (acc * K) >> 16,
    # K = round(10/33 * 2^16) = 19859
    return (acc * 19859) >> 16


# ------------------------------------------------------------------ ZC
@dataclass
class ZCParams:
    G: int = 6         # guard bits in the low-pass filter state
    s: int = 3         # filter shift (alpha = 2^-s), two stages
    F: int = 10        # fractional bits of the crossing time (samples)
    FQ: int = 16       # fractional bits of the frequency output (Hz)
    CNT: int = 16      # sample counter width (wraps)
    HOLD: int = 64     # hold-off: crossings within HOLD samples of the last are ignored


def zc_int(xs, p: ZCParams = ZCParams()):
    y1 = y2 = 0
    prev = 0
    n = 0
    mask = (1 << (p.CNT + p.F)) - 1
    tcs, recs, fq = [], [], []
    hold = 0
    for x in xs:
        x = int(x)
        y1 += ((x << p.G) - y1) >> p.s
        y2 += (y1 - y2) >> p.s
        if hold:
            hold -= 1
        if prev < 0 <= y2 and hold == 0:
            hold = p.HOLD
            frac = _div((-prev) << p.F, y2 - prev)           # in [0, 2^F)
            tc = (((n - 1) << p.F) + frac) & mask
            tcs.append(tc)
            if len(tcs) >= 3:
                per2 = (tcs[-1] - tcs[-3]) & mask               # 2 cycles, 2^-F samples
                f = _div((2 * FSI) << (p.F + p.FQ), per2)       # 2^-FQ Hz
                fq.append(f)
                r = _rocof(fq[-10:], p.FQ) if len(fq) >= ROCOF_W else None
                recs.append((n, tcs[-1], tcs[-3], f, r))
        prev = y2
        n += 1
    return recs


def run_zc(xs, p: ZCParams = ZCParams()):
    from scipy.signal import group_delay
    a = 2.0 ** -p.s
    _, g = group_delay(([a], [1, -(1 - a)]), w=[F0], fs=FS)
    shift = 2 * g[0]                                   # samples, two stages
    recs = zc_int(xs, p)
    LAST_AVAIL["f"] = np.array([r[0] for r in recs]) / FS
    LAST_AVAIL["r"] = np.array([r[0] for r in recs if r[4] is not None]) / FS
    mask = (1 << (p.CNT + p.F)) - 1
    # unwrap crossing times
    tf, f, tr, r = [], [], [], []
    for n, t1, t3, fi, ri in recs:
        base = n - ((n - (t1 >> p.F)) & ((1 << p.CNT) - 1))   # unwrapped sample of t1
        t1u = base + (t1 & ((1 << p.F) - 1)) / 2 ** p.F
        span = ((t1 - t3) & mask) / 2 ** p.F
        tc = (t1u - span / 2 - shift) / FS
        tf.append(tc)
        f.append(fi / 2 ** p.FQ)
        if ri is not None:
            tr.append(tc)
            r.append(ri / 2 ** p.FQ)
    tf, tr = np.array(tf), np.array(tr)
    # ROCOF tag: centre of the ROCOF_W frequency tags
    if len(tr):
        tr = tr - (ROCOF_W - 1) / 2 / F0
    return (tf, np.array(f)), (tr, np.array(r))


# ------------------------------------------------------------------ FLL
@dataclass
class FLLParams:
    A: int = 14        # amplitude scale: input normalised to ~2^A
    C: int = 28        # fractional bits of c = w Ts
    gshift: int = 7    # gamma Ts = 2^-gshift  (gamma = 50 at 6400 Hz)
    FQ: int = 16
    R: int = 20        # fractional bits of the reciprocal 1/(v1^2+v2^2)
    INV_LAT: int = 32  # samples from starting the reciprocal division to using it
    F_MIN: float = 40.0   # clamp of the loop frequency (Hz)
    F_MAX: float = 60.0
    K0: int = 64       # cycle-counter start: with the ~20 ms loop delay the time
                       # tags fall on the reporting grid (multiples of 1/f0)


def fll_int(xs, in_shift, p: FLLParams = FLLParams()):
    """in_shift: left shift applied to ADC samples so that the amplitude is
    about 2^A (fixed at installation from the ADC full scale)."""
    C = p.C
    c = round(2 * np.pi * F0 / FS * 2 ** C)
    c_min = round(2 * np.pi * p.F_MIN / FS * 2 ** C)
    c_max = round(2 * np.pi * p.F_MAX / FS * 2 ** C)
    mag_floor = 1 << (2 * p.A - 4)          # amplitude >= 1/4 of nominal
    k1 = round(FS / (2 * np.pi) * 2 ** 24)    # fs / 2pi in 2^-24
    v1 = v2 = 0
    inv = 0
    inv_next = None
    inv_at = -1
    ready = False
    csum = 0
    sums = []
    recs, fq = [], []
    for n, x in enumerate(xs):
        v = int(x) << in_shift if in_shift >= 0 else int(x) >> -in_shift
        e = v - v1
        # k = 1:  v1 += c (e - v2) ;  v2 += c v1   (rounded)
        v1 += _rs((e - v2) * c, C)
        v2 += _rs(v1 * c, C)
        k = (n + p.K0) % N
        if k == 0 and n > 0:
            # reciprocal of the squared amplitude, refreshed once per cycle by
            # a serial division; it takes effect INV_LAT samples later
            mag2 = max(v1 * v1 + v2 * v2, mag_floor)
            inv_next = _div(1 << (p.R + 2 * p.A), mag2)
            inv_at = n + p.INV_LAT
        if n == inv_at:
            inv = inv_next
            ready = True
        if ready:
            # dc = 2^-gshift * e * v2 * c / (v1^2 + v2^2), full precision,
            # one rounding (intermediate rounding creates a dead zone)
            t = _rs((e * v2) * inv, p.R)           # e v2 / mag2, in 2^-2A
            c -= _rs(t * c, 2 * p.A + p.gshift)
            c = min(max(c, c_min), c_max)
        csum += c
        if k == N - 1:
            sums.append(csum)
            csum = 0
            if len(sums) >= 2:
                cbar = (sums[-1] + sums[-2]) >> 8               # / 2N, still 2^-C
                # f = asin(c/2) fs / pi ~ c fs / (2 pi) (1 + c^2 / 24)
                sq = (cbar * cbar) >> (2 * C - 28)              # c^2 in 2^-28
                corr = (1 << 28) + ((sq * 43691) >> 20)         # /24 = *43691 / 2^20
                f = (((cbar * k1) >> (C + 24 - p.FQ)) * corr) >> 28
                fq.append(f)
                r = _rocof(fq[-10:], p.FQ) if len(fq) >= ROCOF_W else None
                recs.append((n, f, r))
    return recs


def run_fll(xs, in_shift, p: FLLParams = FLLParams(), delay=None):
    recs = fll_int(xs, in_shift, p)
    LAST_AVAIL["f"] = np.array([r[0] for r in recs]) / FS
    LAST_AVAIL["r"] = np.array([r[0] for r in recs if r[2] is not None]) / FS
    D = FLL_INT_DELAY if delay is None else delay
    tf, f, tr, r = [], [], [], []
    for n, fi, ri in recs:
        t = (n - (2 * N - 1) / 2) / FS - D        # centre of the 2-cycle average
        tf.append(t)
        f.append(fi / 2 ** p.FQ)
        if ri is not None:
            tr.append(t - (ROCOF_W - 1) / 2 / F0)
            r.append(ri / 2 ** p.FQ)
    return (np.array(tf), np.array(f)), (np.array(tr), np.array(r))


FLL_INT_DELAY = 0.0

# Set by the run_* wrappers: completion time (s, before hardware processing)
# of each frequency and ROCOF estimate, aligned with the returned series.
LAST_AVAIL = {"f": None, "r": None}


# ------------------------------------------------------------------ PHASOR
@dataclass
class PhasorParams:
    L: int = 12        # LUT coefficient bits (signed, amplitude 2^(L-1)-1)
    T: int = 24        # angle resolution: 2^-T turns
    ITER: int = 20     # CORDIC iterations
    FQ: int = 16
    K0: int = N - 1    # initial cycle-counter value: puts the time tags on the
                       # reporting grid (multiples of 1/f0), as a PPS-aligned PMU does


def _lut(p):
    amp = (1 << (p.L - 1)) - 1
    q = [round(amp * np.sin(2 * np.pi * k / N)) for k in range(N // 4 + 1)]
    def sin_(k):
        k %= N
        if k <= N // 4:
            return q[k]
        if k <= N // 2:
            return q[N // 2 - k]
        if k <= 3 * N // 4:
            return -q[k - N // 2]
        return -q[N - k]
    def cos_(k):
        return sin_(k + N // 4)
    return sin_, cos_


def _cordic_atan2(y, x, p):
    """Angle of (x, y) in 2^-T turns by CORDIC vectoring."""
    T = p.T
    angles = [round(np.arctan(2.0 ** -i) / (2 * np.pi) * 2 ** T) for i in range(p.ITER)]
    z = 0
    if x < 0:                       # pre-rotate by 180 degrees
        x, y = -x, -y
        z = 1 << (T - 1)
    for i in range(p.ITER):
        if y > 0:
            x, y, z = x + (y >> i), y - (x >> i), z + angles[i]
        else:
            x, y, z = x - (y >> i), y + (x >> i), z - angles[i]
    return z & ((1 << T) - 1)


def phasor_int(xs, p: PhasorParams = PhasorParams()):
    sin_, cos_ = _lut(p)
    A = {"i": 0, "q": 0}
    Tt = {"i": 0, "q": 0}
    Sacc = {"i": 0, "q": 0}
    prevA = prevT = None
    angs, fq, recs = [], [], []
    tmask = (1 << p.T) - 1
    for n, x in enumerate(xs):
        k = (n + p.K0) % N
        u = {"i": int(x) * cos_(k), "q": -int(x) * sin_(k)}
        for ch in ("i", "q"):
            Sacc[ch] += u[ch]          # running sum within the cycle
            Tt[ch] += Sacc[ch]         # sum of running sums: weights N..1
        if k == N - 1:
            curA, curT = dict(Sacc), dict(Tt)
            if prevA is not None:
                # triangle over cycles k-1 (rising) and k (falling)
                y = {ch: (N + 1) * prevA[ch] - prevT[ch] + curT[ch] - curA[ch] for ch in ("i", "q")}
                angs.append(_cordic_atan2(y["q"], y["i"], p))
                if len(angs) >= 3:
                    d = (angs[-1] - angs[-3]) & tmask
                    if d >= 1 << (p.T - 1):
                        d -= 1 << p.T
                    # f = f0 + d turns / (2 cycles) * f0  = f0 + d * 25 (in Hz, d in turns)
                    f = (int(F0) << p.FQ) + ((d * 25) >> (p.T - p.FQ))
                    fq.append(f)
                    r = _rocof(fq[-10:], p.FQ) if len(fq) >= ROCOF_W else None
                    recs.append((n, f, r))
            prevA, prevT = curA, curT
            for ch in ("i", "q"):
                Sacc[ch] = 0
                Tt[ch] = 0
    return recs


def run_phasor(xs, p: PhasorParams = PhasorParams()):
    recs = phasor_int(xs, p)
    LAST_AVAIL["f"] = np.array([r[0] for r in recs]) / FS
    LAST_AVAIL["r"] = np.array([r[0] for r in recs if r[2] is not None]) / FS
    tf, f, tr, r = [], [], [], []
    for n, fi, ri in recs:
        # angle k is centred at the boundary of its two cycles (n - N + 1/2 ...);
        # frequency uses angles k and k-2: centred one cycle before angle k
        t_ang = (n - N) / FS            # triangle peak: last sample of the previous cycle
        t = t_ang - 1 / F0
        tf.append(t)
        f.append(fi / 2 ** p.FQ)
        if ri is not None:
            tr.append(t - (ROCOF_W - 1) / 2 / F0)
            r.append(ri / 2 ** p.FQ)
    return (np.array(tf), np.array(f)), (np.array(tr), np.array(r))


# ------------------------------------------------------- PHASOR, half-cycle rate
@dataclass
class PhasorHalfParams:
    L: int = 10        # LUT coefficient bits
    T: int = 18        # angle resolution: 2^-T turns
    ITER: int = 16     # CORDIC iterations
    FQ: int = 16
    K0: int = 31       # cycle-counter start: frequency tags on the 10 ms grid


def phasor_half_int(xs, p: PhasorHalfParams = PhasorHalfParams()):
    """Phasor estimator with angles every half cycle (H = N/2 samples).

    The two-cycle triangular filter is assembled from four half-cycle blocks
    (b-3 .. b), each keeping its sum S and sum of running sums T:
        y = (H+1) S0 - T0 + (2H+1) S1 - T1 + T2 + (H-1) S2 + T3 - S3
    which gives the weights 1..N, N-1..0 of the P-class reference filter.
    Frequency from angles half a cycle apart (cancels the 2f ripple of a
    single-phase input at nominal frequency, whose period is half a cycle):
        f = f0 + d / (H / fs) = f0 + 100 d   (d in turns)
    ROCOF from frequencies one cycle apart: (f_k - f_k-2) * 50.
    Records: (n, f, r) at every half-cycle boundary."""
    sin_, cos_ = _lut(PhasorParams(L=p.L))
    H = N // 2
    Sacc = {"i": 0, "q": 0}
    Tt = {"i": 0, "q": 0}
    blocks = []                         # (S, T) per channel, last 4 half-blocks
    angs, fq, recs = [], [], []
    tmask = (1 << p.T) - 1
    for n, x in enumerate(xs):
        k = (n + p.K0) % N
        u = {"i": int(x) * cos_(k), "q": -int(x) * sin_(k)}
        for ch in ("i", "q"):
            Sacc[ch] += u[ch]
            Tt[ch] += Sacc[ch]
        if k % H == H - 1:
            blocks.append(({c: Sacc[c] for c in "iq"}, {c: Tt[c] for c in "iq"}))
            blocks = blocks[-4:]
            Sacc = {"i": 0, "q": 0}
            Tt = {"i": 0, "q": 0}
            if len(blocks) == 4:
                (S0, T0), (S1, T1), (S2, T2), (S3, T3) = blocks
                y = {c: (H + 1) * S0[c] - T0[c] + (2 * H + 1) * S1[c] - T1[c]
                     + T2[c] + (H - 1) * S2[c] + T3[c] - S3[c] for c in "iq"}
                angs.append(_cordic_atan2(y["q"], y["i"], PhasorParams(T=p.T, ITER=p.ITER)))
                if len(angs) >= 2:
                    d = (angs[-1] - angs[-2]) & tmask
                    if d >= 1 << (p.T - 1):
                        d -= 1 << p.T
                    f = (int(F0) << p.FQ) + ((d * 100) >> (p.T - p.FQ))
                    fq.append(f)
                    r = (fq[-1] - fq[-3]) * 50 if len(fq) >= 3 else None
                    recs.append((n, f, r))
    return recs


def run_phasor_half(xs, p: PhasorHalfParams = PhasorHalfParams()):
    recs = phasor_half_int(xs, p)
    LAST_AVAIL["f"] = np.array([r[0] for r in recs]) / FS
    LAST_AVAIL["r"] = np.array([r[0] for r in recs if r[2] is not None]) / FS
    H = N // 2
    tf, f, tr, r = [], [], [], []
    for n, fi, ri in recs:
        t = (n - N - H / 2) / FS          # midway between the two angle centres
        tf.append(t)
        f.append(fi / 2 ** p.FQ)
        if ri is not None:
            tr.append(t - H / FS)         # centre of f_k-2 .. f_k
            r.append(ri / 2 ** p.FQ)
    return (np.array(tf), np.array(f)), (np.array(tr), np.array(r))


# ------------------------------------------------- PHASOR, one-cycle filter
@dataclass
class Phasor1Params:
    L: int = 10        # LUT coefficient bits
    T: int = 18        # angle resolution: 2^-T turns
    ITER: int = 16     # CORDIC iterations
    FQ: int = 16
    K0: int = N - 1    # cycle-counter start: time tags on the reporting grid
    DCB: int = 8       # DC blocker: 0 = off, else k with x -= acc >> k,
                       # acc += x - (acc >> k)  (time constant 2^k samples)


def phasor1_int(xs, p: Phasor1Params = Phasor1Params()):
    """Phasor estimator with a one-cycle triangular filter (two half-cycle
    boxcars in cascade), evaluated every half cycle (H = N/2 samples). With S
    and T the sum and sum of running sums of each half-cycle block, the
    filter output over the last two blocks is
        y = (H+1) S_prev - T_prev + T_cur - S_cur   (weights 1..64, 63..0),
    kept as one partial sum P = (H+1) S - T of the previous block.
    Angles every half cycle; frequency and ROCOF over one-cycle baselines:
        f = f0 + 50 (theta_k - theta_k-2)   (theta in turns)
        ROCOF = 50 (f_k - f_k-2).
    All time tags fall on the half-cycle grid. Records: (n, f, r)."""
    sin_, cos_ = _lut(PhasorParams(L=p.L))
    H = N // 2
    Sacc = {"i": 0, "q": 0}
    Tt = {"i": 0, "q": 0}
    P = None
    angs, fq, recs = [], [], []
    tmask = (1 << p.T) - 1
    acc = 0
    for n, x in enumerate(xs):
        k = (n + p.K0) % N
        x = int(x)
        if p.DCB:
            m = acc >> p.DCB
            acc += x - m
            x = x - m
        u = {"i": x * cos_(k), "q": -x * sin_(k)}
        for ch in ("i", "q"):
            Sacc[ch] += u[ch]
            Tt[ch] += Sacc[ch]
        if k % H == H - 1:
            if P is not None:
                y = {c: P[c] + Tt[c] - Sacc[c] for c in "iq"}
                angs.append(_cordic_atan2(y["q"], y["i"], PhasorParams(T=p.T, ITER=p.ITER)))
                if len(angs) >= 3:
                    d = (angs[-1] - angs[-3]) & tmask
                    if d >= 1 << (p.T - 1):
                        d -= 1 << p.T
                    f = (int(F0) << p.FQ) + ((d * 50) >> (p.T - p.FQ))
                    fq.append(f)
                    r = (fq[-1] - fq[-3]) * 50 if len(fq) >= 3 else None
                    recs.append((n, f, r))
            P = {c: (H + 1) * Sacc[c] - Tt[c] for c in "iq"}
            Sacc = {"i": 0, "q": 0}
            Tt = {"i": 0, "q": 0}
    return recs


def run_phasor1(xs, p: Phasor1Params = Phasor1Params()):
    recs = phasor1_int(xs, p)
    LAST_AVAIL["f"] = np.array([r[0] for r in recs]) / FS
    LAST_AVAIL["r"] = np.array([r[0] for r in recs if r[2] is not None]) / FS
    H = N // 2
    tf, f, tr, r = [], [], [], []
    for n, fi, ri in recs:
        t = (n - H - H) / FS              # angle centre n - H, minus half the one-cycle baseline
        tf.append(t)
        f.append(fi / 2 ** p.FQ)
        if ri is not None:
            tr.append(t - H / FS)         # centre of f_k-2 .. f_k
            r.append(ri / 2 ** p.FQ)
    return (np.array(tf), np.array(f)), (np.array(tr), np.array(r))
