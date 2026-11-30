"""
One-cycle phasor frequency/ROCOF estimator (Amaranth), bit-exact with
int_models.phasor1_int.

Per sample: u_i = x cos(k), u_q = -x sin(k) (quarter-wave LUT), S += u,
T += S per channel. At every half-cycle boundary the one-cycle triangular
filter output is y = P + T - S (weights 1..64, 63..0), and the finished block
is folded into the one partial sum per channel, P = (H+1) S - T. A DC blocker
(one accumulator, time constant 2^DCB samples) precedes the demodulator,
because the one-cycle filter does not null the line-frequency component that
a DC offset becomes after demodulation. The adder
inputs are held at zero except on boundary samples (operand isolation). A
serial CORDIC (ITER iterations, one per clock) gives the angle in 2^-T turns
every half cycle;
    f = (f0 << FQ) + ((angle_k - angle_k-2) * 50 >> (T - FQ)),
    ROCOF = 50 (f_k - f_k-2)   (one-cycle baselines).
"""
import os
import sys

import numpy as np
from amaranth import Array, Const, Elaboratable, Module, Mux, Signal, signed, unsigned

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from int_models import Phasor1Params, N, F0


class Phasor1Estimator(Elaboratable):
    def __init__(self, B=12, p: Phasor1Params = Phasor1Params()):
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
        H = N // 2
        amp = (1 << (p.L - 1)) - 1
        rom = Array(Const(round(amp * np.sin(2 * np.pi * k / N)), signed(p.L)) for k in range(N // 4 + 1))
        Q4 = N // 4

        k = Signal(range(N), init=p.K0)

        def sin_of(j):
            jj = Signal(range(N))
            m.d.comb += jj.eq(j)
            out = Signal(signed(p.L))
            with m.If(jj <= Q4):
                m.d.comb += out.eq(rom[jj])
            with m.Elif(jj <= 2 * Q4):
                m.d.comb += out.eq(rom[2 * Q4 - jj])
            with m.Elif(jj <= 3 * Q4):
                m.d.comb += out.eq(-rom[jj - 2 * Q4])
            with m.Else():
                m.d.comb += out.eq(-rom[N - jj])
            return out

        # DC blocker: m = acc >> DCB, acc += x - m, x' = x - m
        if p.DCB:
            acc = Signal(signed(B + p.DCB))
            mdc = Signal(signed(B))
            xd = Signal(signed(B + 1))
            m.d.comb += [mdc.eq(acc >> p.DCB), xd.eq(self.x - mdc)]
            with m.If(self.x_valid):
                m.d.sync += acc.eq(acc + xd)
            xin = xd
        else:
            xin = self.x

        s_k = sin_of(k)
        c_k = sin_of((k + Q4) % N)

        PW = B + (1 if p.DCB else 0) + p.L
        SW = PW + 7                      # 64-term block sum
        TW = PW + 14                     # 64 running sums
        YW = PW + 15                     # triangle output (weights up to 64 over 128 samples)
        ui = Signal(signed(PW))
        uq = Signal(signed(PW))
        m.d.comb += [ui.eq(xin * c_k), uq.eq(-(xin * s_k))]

        S = {c: Signal(signed(SW), name=f"S{c}") for c in "iq"}
        T = {c: Signal(signed(TW), name=f"T{c}") for c in "iq"}
        Sn = {c: Signal(signed(SW), name=f"Sn{c}") for c in "iq"}
        Tn = {c: Signal(signed(TW), name=f"Tn{c}") for c in "iq"}
        for c, u in (("i", ui), ("q", uq)):
            m.d.comb += [Sn[c].eq(S[c] + u), Tn[c].eq(T[c] + Sn[c])]
        P = {c: Signal(signed(YW), name=f"P{c}") for c in "iq"}
        haveP = Signal()
        bnd = Signal()
        m.d.comb += bnd.eq(self.x_valid & ((k == H - 1) | (k == N - 1)))
        Sg = {c: Signal(signed(SW), name=f"Sg{c}") for c in "iq"}
        Tg = {c: Signal(signed(TW), name=f"Tg{c}") for c in "iq"}
        for c in "iq":
            m.d.comb += [Sg[c].eq(Mux(bnd, Sn[c], 0)), Tg[c].eq(Mux(bnd, Tn[c], 0))]

        cx = Signal(signed(YW + 2))
        cy = Signal(signed(YW + 2))
        cz = Signal(unsigned(p.T))
        it = Signal(range(p.ITER + 1))
        busy = Signal()
        angles = Array(Const(round(np.arctan(2.0 ** -i) / (2 * np.pi) * 2 ** p.T), unsigned(p.T))
                       for i in range(p.ITER))
        ang1 = Signal(unsigned(p.T))         # angle_k-1
        ang2 = Signal(unsigned(p.T))         # angle_k-2
        nang = Signal(range(3))
        f1 = Signal(unsigned(24))            # f_k-1
        f2 = Signal(unsigned(24))            # f_k-2
        nf = Signal(range(3))
        m.d.sync += [self.f_valid.eq(0), self.r_valid.eq(0)]

        with m.If(self.x_valid):
            m.d.sync += k.eq(Mux(k == N - 1, 0, k + 1))
            with m.If(bnd):
                with m.If(haveP):
                    y = {}
                    for c in "iq":
                        y[c] = Signal(signed(YW), name=f"y{c}")
                        m.d.comb += y[c].eq(P[c] + Tg[c] - Sg[c])
                    with m.If(y["i"] < 0):
                        m.d.sync += [cx.eq(-y["i"]), cy.eq(-y["q"]), cz.eq(1 << (p.T - 1))]
                    with m.Else():
                        m.d.sync += [cx.eq(y["i"]), cy.eq(y["q"]), cz.eq(0)]
                    m.d.sync += [busy.eq(1), it.eq(0)]
                for c in "iq":
                    m.d.sync += [P[c].eq((H + 1) * Sg[c] - Tg[c]), S[c].eq(0), T[c].eq(0)]
                m.d.sync += haveP.eq(1)
            with m.Else():
                for c in "iq":
                    m.d.sync += [S[c].eq(Sn[c]), T[c].eq(Tn[c])]

        with m.If(busy):
            with m.If(cy > 0):
                m.d.sync += [cx.eq(cx + (cy >> it)), cy.eq(cy - (cx >> it)), cz.eq(cz + angles[it])]
            with m.Else():
                m.d.sync += [cx.eq(cx - (cy >> it)), cy.eq(cy + (cx >> it)), cz.eq(cz - angles[it])]
            m.d.sync += it.eq(it + 1)
            with m.If(it == p.ITER - 1):
                m.d.sync += busy.eq(0)
                znew = Signal(unsigned(p.T))
                m.d.comb += znew.eq(Mux(cy > 0, cz + angles[it], cz - angles[it]))
                m.d.sync += [ang1.eq(znew), ang2.eq(ang1)]
                with m.If(nang < 2):
                    m.d.sync += nang.eq(nang + 1)
                with m.Else():
                    d = Signal(signed(p.T))
                    m.d.comb += d.eq((znew - ang2).as_signed())
                    f = Signal(unsigned(24))
                    m.d.comb += f.eq((int(F0) << p.FQ) + ((d * 50) >> (p.T - p.FQ)))
                    m.d.sync += [self.f_out.eq(f), self.f_valid.eq(1), f1.eq(f), f2.eq(f1)]
                    with m.If(nf < 2):
                        m.d.sync += nf.eq(nf + 1)
                    with m.Else():
                        dr = Signal(signed(25))
                        m.d.comb += dr.eq(f - f2)
                        m.d.sync += [self.r_out.eq(dr * 50), self.r_valid.eq(1)]
        return m
