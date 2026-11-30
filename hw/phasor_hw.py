"""
Phasor frequency/ROCOF estimator (Amaranth), bit-exact with
int_models.phasor_int.

Per sample: u_i = x cos(k), u_q = -x sin(k) (quarter-wave LUT, k = n mod N),
S += u; T += S (both channels). At the last sample of each cycle the
2-cycle triangular filter output is y = (N+1) A_prev - T_prev + T_cur - A_cur;
a serial CORDIC (ITER iterations, one per clock) gives the angle in 2^-T
turns; f = (f0 << FQ) + ((angle_k - angle_k-2) * 25 >> (T - FQ)).
"""
import os
import sys

import numpy as np
from amaranth import Array, Const, Elaboratable, Module, Mux, Signal, signed, unsigned

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import RocofFit
from int_models import PhasorParams, N, F0


class PhasorEstimator(Elaboratable):
    def __init__(self, B=12, p: PhasorParams = PhasorParams(L=10, T=16, ITER=14)):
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
        amp = (1 << (p.L - 1)) - 1
        q = [round(amp * np.sin(2 * np.pi * k / N)) for k in range(N // 4 + 1)]
        rom = Array(Const(v, signed(p.L)) for v in q)
        Q4 = N // 4

        k = Signal(range(N), init=p.K0)
        # quarter-wave sine of index j (0..N-1)
        def sin_of(j):
            jj = Signal(range(N), name=None)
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

        s_k = sin_of(k)
        c_k = sin_of((k + Q4) % N)

        PW = B + p.L                     # product width
        SW = PW + 8                      # S accumulator: 128 terms
        TW = PW + 16                     # T accumulator: sum of S over 128
        YW = TW + 3                      # triangle output
        ui = Signal(signed(PW))
        uq = Signal(signed(PW))
        m.d.comb += [ui.eq(self.x * c_k), uq.eq(-(self.x * s_k))]

        S = {ch: Signal(signed(SW), name=f"S{ch}") for ch in "iq"}
        T = {ch: Signal(signed(TW), name=f"T{ch}") for ch in "iq"}
        Ap = {ch: Signal(signed(SW), name=f"Ap{ch}") for ch in "iq"}
        Tp = {ch: Signal(signed(TW), name=f"Tp{ch}") for ch in "iq"}
        have_prev = Signal()
        Sn = {ch: Signal(signed(SW), name=f"Sn{ch}") for ch in "iq"}
        Tn = {ch: Signal(signed(TW), name=f"Tn{ch}") for ch in "iq"}
        for ch, u in (("i", ui), ("q", uq)):
            m.d.comb += [Sn[ch].eq(S[ch] + u), Tn[ch].eq(T[ch] + Sn[ch])]
        # operand isolation: the filter-output adders see the cycle sums only on
        # the boundary sample, so they do not toggle on every sample
        bnd = Signal()
        m.d.comb += bnd.eq(self.x_valid & (k == N - 1))
        Sg = {ch: Signal(signed(SW), name=f"Sg{ch}") for ch in "iq"}
        Tg = {ch: Signal(signed(TW), name=f"Tg{ch}") for ch in "iq"}
        for ch in "iq":
            m.d.comb += [Sg[ch].eq(Mux(bnd, Sn[ch], 0)), Tg[ch].eq(Mux(bnd, Tn[ch], 0))]

        # CORDIC registers
        cx = Signal(signed(YW + 2))
        cy = Signal(signed(YW + 2))
        cz = Signal(unsigned(p.T))
        it = Signal(range(p.ITER + 1))
        busy = Signal()
        angles = Array(Const(round(np.arctan(2.0 ** -i) / (2 * np.pi) * 2 ** p.T), unsigned(p.T))
                       for i in range(p.ITER))
        ang = [Signal(unsigned(p.T), name=f"ang{i}") for i in range(3)]   # ang[2] newest
        nang = Signal(range(4))
        fit = m.submodules.fit = RocofFit(25)
        m.d.comb += fit.push.eq(0)
        m.d.sync += self.f_valid.eq(0)

        with m.If(self.x_valid):
            m.d.sync += k.eq(Mux(k == N - 1, 0, k + 1))
            with m.If(k == N - 1):
                for ch in "iq":
                    m.d.sync += [Ap[ch].eq(Sn[ch]), Tp[ch].eq(Tn[ch]), S[ch].eq(0), T[ch].eq(0)]
                m.d.sync += have_prev.eq(1)
                with m.If(have_prev):
                    yi = Signal(signed(YW))
                    yq = Signal(signed(YW))
                    m.d.comb += [yi.eq((N + 1) * Ap["i"] - Tp["i"] + Tg["i"] - Sg["i"]),
                                 yq.eq((N + 1) * Ap["q"] - Tp["q"] + Tg["q"] - Sg["q"])]
                    # pre-rotation by 180 degrees if x < 0
                    with m.If(yi < 0):
                        m.d.sync += [cx.eq(-yi), cy.eq(-yq), cz.eq(1 << (p.T - 1))]
                    with m.Else():
                        m.d.sync += [cx.eq(yi), cy.eq(yq), cz.eq(0)]
                    m.d.sync += [busy.eq(1), it.eq(0)]
            with m.Else():
                for ch in "iq":
                    m.d.sync += [S[ch].eq(Sn[ch]), T[ch].eq(Tn[ch])]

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
                m.d.sync += [ang[0].eq(ang[1]), ang[1].eq(ang[2]), ang[2].eq(znew)]
                with m.If(nang < 3):
                    m.d.sync += nang.eq(nang + 1)
                with m.If(nang >= 2):
                    d = Signal(signed(p.T))
                    m.d.comb += d.eq((znew - ang[1]).as_signed())
                    f = Signal(unsigned(24))
                    m.d.comb += f.eq((int(F0) << p.FQ) + ((d * 25) >> (p.T - p.FQ)))
                    m.d.comb += [fit.push.eq(1), fit.f_in.eq(f)]
                    m.d.sync += [self.f_out.eq(f), self.f_valid.eq(1)]
        m.d.comb += [self.r_valid.eq(fit.r_valid), self.r_out.eq(fit.r_out)]
        return m
