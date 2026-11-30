"""
SOGI-FLL frequency/ROCOF estimator (Amaranth), bit-exact with
int_models.fll_int, built around ONE shared signed multiplier.

The clock runs at RATIO x the sample rate; x_valid is high on the first
clock of each sample period. A micro-sequence computes, one product per
clock on the shared multiplier:
    P0 = (e - v2) c        -> v1n = v1 + rs(P0, C)
    P1 = v1n c             -> v2n = v2 + rs(P1, C)
    P2 = e v2n
    P3 = P2 inv            -> t = rs(P3, R)
    P4 = t c               -> dc = rs(P4, 2A + gshift)
    P5 = v1n^2, P6 = v2n^2 -> mag2 (used once per cycle)
and then commits the sample (c update with clamp, reciprocal schedule,
cycle sums). Once per cycle the reciprocal comes from the serial divider and
the frequency mapping f = c fs/2pi (1 + c^2/24) from a serial multiplier.
"""
import os
import sys

import numpy as np
from amaranth import Elaboratable, Module, Mux, Signal, signed, unsigned

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import RocofFit, SerialDivider, SerialMultiplier
from int_models import FLLParams, N, F0, FS

RATIO = 8


def rs(v, s):
    return (v + (1 << (s - 1))) >> s


class FLLEstimator(Elaboratable):
    ratio = RATIO

    def __init__(self, B=12, p: FLLParams = FLLParams(A=15, C=24, R=16)):
        self.B, self.p = B, p
        self.in_shift = p.A - B + 1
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
        A, C, R = p.A, p.C, p.R
        VW = A + 7
        CW = C - 1
        c0 = round(2 * np.pi * F0 / FS * 2 ** C)
        c_min = round(2 * np.pi * p.F_MIN / FS * 2 ** C)
        c_max = round(2 * np.pi * p.F_MAX / FS * 2 ** C)
        mag_floor = 1 << (2 * A - 4)
        k1 = round(FS / (2 * np.pi) * 2 ** 24)

        v1 = Signal(signed(VW))
        v2 = Signal(signed(VW))
        c = Signal(unsigned(CW), init=c0)
        inv = Signal(unsigned(R + 5))
        ready = Signal()
        k = Signal(range(N), init=p.K0)
        started = Signal()
        inv_cnt = Signal(range(p.INV_LAT + 1))
        inv_pending = Signal()

        # shared multiplier: a (2VW+4 bits) x b (CW+2 bits), signed
        MA, MB = 2 * VW + 4, max(CW + 2, R + 6)
        ma = Signal(signed(MA))
        mb = Signal(signed(MB))
        prod = Signal(signed(MA + MB))
        m.d.comb += prod.eq(ma * mb)

        e = Signal(signed(VW + 2))
        v1n = Signal(signed(VW))
        v2n = Signal(signed(VW))
        p2 = Signal(signed(2 * VW + 4))
        t = Signal(signed(2 * VW + 4))
        dc = Signal(signed(CW + 2))
        sq1 = Signal(unsigned(2 * VW))
        cs = Signal(signed(CW + 1))
        m.d.comb += cs.eq(c)

        div = m.submodules.div = SerialDivider(R + 2 * A + 1, 2 * VW + 1, R + 5)
        mul = m.submodules.mul = SerialMultiplier(64, 32)
        fit = m.submodules.fit = RocofFit(25)
        m.d.comb += [div.start.eq(0), mul.start.eq(0), fit.push.eq(0), ma.eq(0), mb.eq(0)]
        m.d.sync += self.f_valid.eq(0)

        csum = Signal(unsigned(CW + 8))
        s_prev = Signal(unsigned(CW + 8))
        nsums = Signal(range(3))
        cbar = Signal(unsigned(CW))
        sq = Signal(unsigned(64))
        mtmp = Signal(unsigned(64))
        go = Signal()
        m.d.comb += go.eq(0)

        vin = Signal(signed(B + max(self.in_shift, 0) + 1))
        with m.FSM(name="seq"):
            with m.State("WAIT"):
                with m.If(self.x_valid):
                    m.d.comb += vin.eq(self.x << self.in_shift if self.in_shift >= 0
                                       else self.x >> -self.in_shift)
                    m.d.comb += [ma.eq(vin - v1 - v2), mb.eq(cs)]
                    m.d.sync += [e.eq(vin - v1), v1n.eq(v1 + rs(prod, C))]
                    m.next = "P1"
            with m.State("P1"):
                m.d.comb += [ma.eq(v1n), mb.eq(cs)]
                m.d.sync += v2n.eq(v2 + rs(prod, C))
                m.next = "P2"
            with m.State("P2"):
                m.d.comb += [ma.eq(e), mb.eq(v2n)]
                m.d.sync += p2.eq(prod)
                m.next = "P3"
            with m.State("P3"):
                m.d.comb += [ma.eq(p2), mb.eq(inv)]
                m.d.sync += t.eq(rs(prod, R))
                m.next = "P4"
            with m.State("P4"):
                m.d.comb += [ma.eq(t), mb.eq(cs)]
                m.d.sync += dc.eq(rs(prod, 2 * A + p.gshift))
                m.next = "P5"
            with m.State("P5"):
                m.d.comb += [ma.eq(v1n), mb.eq(v1n)]
                m.d.sync += sq1.eq(prod)
                m.next = "P6"
            with m.State("P6"):
                m.d.comb += [ma.eq(v2n), mb.eq(v2n)]
                mag2 = Signal(unsigned(2 * VW + 1))
                m.d.comb += mag2.eq(sq1 + prod)
                # ---- commit the sample (same order as int_models.fll_int)
                m.d.sync += [v1.eq(v1n), v2.eq(v2n), k.eq(Mux(k == N - 1, 0, k + 1)),
                             started.eq(1)]
                with m.If((k == 0) & started):
                    m.d.comb += [div.start.eq(1), div.num.eq(1 << (R + 2 * A)),
                                 div.den.eq(Mux(mag2 < mag_floor, mag_floor, mag2))]
                    m.d.sync += [inv_cnt.eq(p.INV_LAT - 1), inv_pending.eq(1)]
                with m.Elif(inv_pending):
                    m.d.sync += inv_cnt.eq(inv_cnt - 1)
                    with m.If(inv_cnt == 1):
                        m.d.sync += [inv.eq(div.q), inv_pending.eq(0), ready.eq(1)]
                cn = Signal(signed(CW + 3))
                m.d.comb += cn.eq(c - dc)
                c_new = Signal(unsigned(CW))
                m.d.comb += c_new.eq(Mux(ready, Mux(cn < c_min, c_min, Mux(cn > c_max, c_max, cn)), c))
                m.d.sync += c.eq(c_new)
                with m.If(k == N - 1):
                    total = Signal(unsigned(CW + 8))
                    m.d.comb += total.eq(csum + c_new)
                    m.d.sync += [csum.eq(0), s_prev.eq(total)]
                    with m.If(nsums < 2):
                        m.d.sync += nsums.eq(nsums + 1)
                    with m.If(nsums >= 1):
                        m.d.sync += cbar.eq((s_prev + total) >> 8)
                        m.d.comb += go.eq(1)
                with m.Else():
                    m.d.sync += csum.eq(csum + c_new)
                m.next = "WAIT"

        # once-per-cycle frequency mapping
        with m.FSM(name="out"):
            with m.State("IDLE"):
                with m.If(go):
                    m.next = "SQ"
            with m.State("SQ"):
                m.d.comb += [mul.start.eq(1), mul.a.eq(cbar), mul.b.eq(cbar)]
                m.next = "SQW"
            with m.State("SQW"):
                with m.If(mul.done):
                    m.d.sync += sq.eq(mul.p >> (2 * C - 28))
                    m.next = "K1"
            with m.State("K1"):
                m.d.comb += [mul.start.eq(1), mul.a.eq(k1), mul.b.eq(cbar)]
                m.next = "K1W"
            with m.State("K1W"):
                with m.If(mul.done):
                    m.d.sync += mtmp.eq(mul.p >> (C + 24 - p.FQ))
                    m.next = "COR"
            with m.State("COR"):
                corr = Signal(unsigned(32))
                m.d.comb += corr.eq((1 << 28) + ((sq * 43691) >> 20))
                m.d.comb += [mul.start.eq(1), mul.a.eq(mtmp), mul.b.eq(corr)]
                m.next = "CORW"
            with m.State("CORW"):
                with m.If(mul.done):
                    f = Signal(unsigned(24))
                    m.d.comb += f.eq(mul.p >> 28)
                    m.d.comb += [fit.push.eq(1), fit.f_in.eq(f)]
                    m.d.sync += [self.f_out.eq(f), self.f_valid.eq(1)]
                    m.next = "IDLE"
        m.d.comb += [self.r_valid.eq(fit.r_valid), self.r_out.eq(fit.r_out)]
        return m
