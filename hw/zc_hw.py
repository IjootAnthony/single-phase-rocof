"""
Zero-crossing frequency/ROCOF estimator (Amaranth), bit-exact with
int_models.zc_int.

Per sample (one sample per clock, x_valid every clock):
    y1 += ((x << G) - y1) >> s ;  y2 += (y1 - y2) >> s
On a positive-going crossing (prev < 0 <= y2), the serial divider computes
    frac = ((-prev) << F) / (y2 - prev)          (F quotient bits)
then tc = ((n - 1) << F) + frac (mod 2^(CNT+F)) is pushed into a 3-entry
history; from the third crossing on, the divider computes
    f = ((2 fs) << (F + FQ)) / ((tc[-1] - tc[-3]) mod 2^(CNT+F))
and f is pushed into the ROCOF fit.
"""
import sys, os
from amaranth import Elaboratable, Module, Signal, signed, unsigned, Mux

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import SerialDivider, RocofFit
from int_models import ZCParams, FSI


class ZCEstimator(Elaboratable):
    def __init__(self, B=12, p: ZCParams = ZCParams(G=2, F=8)):
        self.B, self.p = B, p
        self.x = Signal(signed(B))
        self.x_valid = Signal()
        self.f_valid = Signal()
        self.f_out = Signal(unsigned(24))
        self.r_valid = Signal()
        self.r_out = Signal(signed(24))

    def ports(self):
        return [self.x, self.x_valid, self.f_valid, self.f_out, self.r_valid, self.r_out]

    def elaborate(self, platform):
        m = Module()
        p, B = self.p, self.B
        YW = B + p.G + 2
        TW = p.CNT + p.F
        y1 = Signal(signed(YW))
        y2 = Signal(signed(YW))
        prev = Signal(signed(YW))
        n = Signal(unsigned(p.CNT))
        tc = [Signal(unsigned(TW), name=f"tc{i}") for i in range(3)]   # tc[2] newest
        ncross = Signal(range(4))
        cross_n = Signal(unsigned(p.CNT))

        num_frac_bits = YW + p.F + 1
        num_f = (2 * FSI) << (p.F + p.FQ)
        NUMW = max(num_frac_bits, num_f.bit_length())
        div = m.submodules.div = SerialDivider(NUMW, TW, 24)
        fit = m.submodules.fit = RocofFit(25)

        y1n = Signal(signed(YW))
        y2n = Signal(signed(YW))
        m.d.comb += [
            y1n.eq(y1 + ((((self.x << p.G)) - y1) >> p.s)),
            y2n.eq(y2 + ((y1n - y2) >> p.s)),
        ]
        m.d.comb += [div.start.eq(0), fit.push.eq(0)]
        m.d.sync += self.f_valid.eq(0)

        crossing = Signal()
        hold = Signal(range(p.HOLD + 1))
        m.d.comb += crossing.eq(self.x_valid & (prev < 0) & (y2n >= 0) & (hold == 0))

        with m.If(self.x_valid):
            m.d.sync += [y1.eq(y1n), y2.eq(y2n), prev.eq(y2n), n.eq(n + 1)]
            with m.If(crossing):
                m.d.sync += hold.eq(p.HOLD - 1)
            with m.Elif(hold != 0):
                m.d.sync += hold.eq(hold - 1)

        with m.FSM():
            with m.State("IDLE"):
                with m.If(crossing):
                    m.d.comb += [div.start.eq(1),
                                 div.num.eq((-prev).as_unsigned() << p.F),
                                 div.den.eq((y2n - prev).as_unsigned())]
                    m.d.sync += cross_n.eq(n - 1)
                    m.next = "FRAC"
            with m.State("FRAC"):
                with m.If(div.done):
                    tnew = Signal(unsigned(TW))
                    m.d.comb += tnew.eq((cross_n << p.F) + div.q)
                    m.d.sync += [tc[0].eq(tc[1]), tc[1].eq(tc[2]), tc[2].eq(tnew)]
                    with m.If(ncross < 3):
                        m.d.sync += ncross.eq(ncross + 1)
                    with m.If(ncross >= 2):
                        m.next = "FSTART"
                    with m.Else():
                        m.next = "IDLE"
            with m.State("FSTART"):
                per2 = Signal(unsigned(TW))
                m.d.comb += [per2.eq(tc[2] - tc[0]),
                             div.start.eq(1), div.num.eq(num_f), div.den.eq(per2)]
                m.next = "FREQ"
            with m.State("FREQ"):
                with m.If(div.done):
                    m.d.comb += [fit.push.eq(1), fit.f_in.eq(div.q)]
                    m.d.sync += [self.f_out.eq(div.q), self.f_valid.eq(1)]
                    m.next = "IDLE"
        m.d.comb += [self.r_valid.eq(fit.r_valid), self.r_out.eq(fit.r_out)]
        return m
