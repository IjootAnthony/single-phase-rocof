"""
Shared hardware blocks for the estimator generators (Amaranth 0.5).

SerialDivider  unsigned restoring division, one quotient bit per clock,
               for quotients known to fit in q_bits (checked by the caller's
               arithmetic): q = floor(num / den).
RocofFit       W = 10: keeps the last 10 frequency values and computes
               ((sum (2j-9) f_j) * 19859) >> 16 serially over 10 clocks;
               W = 3: 25 (f_k - f_k-2) from two registers. Both exactly as
               int_models._rocof.
"""
from amaranth import Elaboratable, Module, Signal, signed, unsigned, Array, Const


class SerialDivider(Elaboratable):
    def __init__(self, num_bits, den_bits, q_bits):
        self.num_bits, self.den_bits, self.q_bits = num_bits, den_bits, q_bits
        self.start = Signal()
        self.num = Signal(unsigned(num_bits))
        self.den = Signal(unsigned(den_bits))
        self.busy = Signal()
        self.done = Signal()
        self.q = Signal(unsigned(q_bits))

    def elaborate(self, platform):
        m = Module()
        Q = self.q_bits
        # remainder starts as num >> Q (< den because the quotient fits in Q bits)
        rem = Signal(unsigned(self.den_bits + 1))
        low = Signal(unsigned(Q))
        cnt = Signal(range(Q + 1))
        den = Signal(unsigned(self.den_bits))       # latched at start
        m.d.sync += self.done.eq(0)
        trial = Signal(unsigned(self.den_bits + 2))
        m.d.comb += trial.eq((rem << 1) | low[Q - 1])
        with m.If(self.start & ~self.busy):
            m.d.sync += [rem.eq(self.num >> Q), low.eq(self.num[:Q]), den.eq(self.den),
                         cnt.eq(Q), self.busy.eq(1), self.q.eq(0)]
        with m.Elif(self.busy):
            with m.If(trial >= den):
                m.d.sync += [rem.eq(trial - den), self.q.eq((self.q << 1) | 1)]
            with m.Else():
                m.d.sync += [rem.eq(trial), self.q.eq(self.q << 1)]
            m.d.sync += [low.eq(low << 1), cnt.eq(cnt - 1)]
            with m.If(cnt == 1):
                m.d.sync += [self.busy.eq(0), self.done.eq(1)]
        return m


class RocofFit(Elaboratable):
    def __init__(self, f_bits, r_bits=24, W=None):
        import int_models
        self.W = int_models.ROCOF_W if W is None else W
        self.f_bits, self.r_bits = f_bits, r_bits
        self.push = Signal()                 # new frequency value
        self.f_in = Signal(signed(f_bits))
        self.r_valid = Signal()
        self.r_out = Signal(signed(r_bits))

    def elaborate(self, platform):
        m = Module()
        if self.W == 3:
            f1 = Signal(signed(self.f_bits))      # f_k-1
            f2 = Signal(signed(self.f_bits))      # f_k-2
            count = Signal(range(3))
            d = Signal(signed(self.f_bits + 1))
            m.d.comb += d.eq(self.f_in - f2)
            m.d.sync += self.r_valid.eq(0)
            with m.If(self.push):
                m.d.sync += [f2.eq(f1), f1.eq(self.f_in)]
                with m.If(count < 2):
                    m.d.sync += count.eq(count + 1)
                with m.Else():
                    m.d.sync += [self.r_out.eq((d << 4) + (d << 3) + d), self.r_valid.eq(1)]
            return m
        regs = Array(Signal(signed(self.f_bits), name=f"f{j}") for j in range(10))
        count = Signal(range(11))
        busy = Signal()
        j = Signal(range(11))
        acc = Signal(signed(self.f_bits + 9))
        weights = Array(Const(2 * k - 9, signed(5)) for k in range(10))
        with m.If(self.push):
            # shift in: regs[9] is the newest, regs[0] the oldest
            for k in range(9):
                m.d.sync += regs[k].eq(regs[k + 1])
            m.d.sync += regs[9].eq(self.f_in)
            with m.If(count < 10):
                m.d.sync += count.eq(count + 1)
            with m.If(count >= 9):
                m.d.sync += [busy.eq(1), j.eq(0), acc.eq(0)]
        m.d.sync += self.r_valid.eq(0)
        with m.If(busy & ~self.push):
            m.d.sync += [acc.eq(acc + weights[j] * regs[j]), j.eq(j + 1)]
            with m.If(j == 9):
                m.d.sync += busy.eq(0)
                prod = Signal(signed(self.f_bits + 9 + 16))
                m.d.comb += prod.eq((acc + weights[j] * regs[j]) * 19859)
                m.d.sync += [self.r_out.eq(prod >> 16), self.r_valid.eq(1)]
        return m


class SerialMultiplier(Elaboratable):
    """Unsigned shift-add multiplier, one bit of b per clock: p = a * b."""

    def __init__(self, a_bits, b_bits):
        self.a_bits, self.b_bits = a_bits, b_bits
        self.start = Signal()
        self.a = Signal(unsigned(a_bits))
        self.b = Signal(unsigned(b_bits))
        self.busy = Signal()
        self.done = Signal()
        self.p = Signal(unsigned(a_bits + b_bits))

    def elaborate(self, platform):
        m = Module()
        a = Signal(unsigned(self.a_bits + self.b_bits))
        b = Signal(unsigned(self.b_bits))
        cnt = Signal(range(self.b_bits + 1))
        m.d.sync += self.done.eq(0)
        with m.If(self.start & ~self.busy):
            m.d.sync += [a.eq(self.a), b.eq(self.b), self.p.eq(0),
                         cnt.eq(self.b_bits), self.busy.eq(1)]
        with m.Elif(self.busy):
            with m.If(b[0]):
                m.d.sync += self.p.eq(self.p + a)
            m.d.sync += [a.eq(a << 1), b.eq(b >> 1), cnt.eq(cnt - 1)]
            with m.If(cnt == 1):
                m.d.sync += [self.busy.eq(0), self.done.eq(1)]
        return m
