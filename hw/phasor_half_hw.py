"""
Half-cycle phasor frequency/ROCOF estimator (Amaranth), bit-exact with
int_models.phasor_half_int.

Per sample: u_i = x cos(k), u_q = -x sin(k) (quarter-wave LUT), S += u,
T += S per channel. The two-cycle triangular filter output
    y = (H+1) S0 - T0 + (2H+1) S1 - T1 + T2 + (H-1) S2 + T3 - S3
(blocks b-3 .. b) is accumulated in three partial sums per channel: at each
half-cycle boundary, with the finished block (S, T),
    y   = P1 + T - S
    P1 <- P2 + T + (H-1) S       (block in the role of S2/T2 for y_b+1)
    P2 <- P3 + (2H+1) S - T      (role S1/T1 for y_b+2)
    P3 <- (H+1) S - T            (role S0/T0 for y_b+3)
which needs 3 registers per channel instead of a 3-block history. A serial CORDIC (ITER
iterations, one per clock) gives the angle in 2^-T turns;
f = (f0 << FQ) + ((angle_k - angle_k-1) * 100 >> (T - FQ)) and
ROCOF = 50 (f_k - f_k-2).
"""
import os
import sys

import numpy as np
from amaranth import Array, Const, Elaboratable, Module, Mux, Signal, signed, unsigned

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from int_models import PhasorHalfParams, N, F0


class PhasorHalfEstimator(Elaboratable):
    def __init__(self, B=12, p: PhasorHalfParams = PhasorHalfParams()):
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

        s_k = sin_of(k)
        c_k = sin_of((k + Q4) % N)

        PW = B + p.L
        SW = PW + 7                      # 64-term block sum
        TW = PW + 14                     # 64 running sums
        YW = PW + 16                     # triangle output (weights up to N over 2N samples)
        ui = Signal(signed(PW))
        uq = Signal(signed(PW))
        m.d.comb += [ui.eq(self.x * c_k), uq.eq(-(self.x * s_k))]

        S = {c: Signal(signed(SW), name=f"S{c}") for c in "iq"}
        T = {c: Signal(signed(TW), name=f"T{c}") for c in "iq"}
        Sn = {c: Signal(signed(SW), name=f"Sn{c}") for c in "iq"}
        Tn = {c: Signal(signed(TW), name=f"Tn{c}") for c in "iq"}
        for c, u in (("i", ui), ("q", uq)):
            m.d.comb += [Sn[c].eq(S[c] + u), Tn[c].eq(T[c] + Sn[c])]
        P = {c: [Signal(signed(YW), name=f"P{c}{j}") for j in (1, 2, 3)] for c in "iq"}
        # operand isolation: the partial-sum adders see the block sums only on
        # boundary samples, so they do not toggle on every sample
        bnd = Signal()
        m.d.comb += bnd.eq(self.x_valid & ((k == H - 1) | (k == N - 1)))
        Sg = {c: Signal(signed(SW), name=f"Sg{c}") for c in "iq"}
        Tg = {c: Signal(signed(TW), name=f"Tg{c}") for c in "iq"}
        for c in "iq":
            m.d.comb += [Sg[c].eq(Mux(bnd, Sn[c], 0)), Tg[c].eq(Mux(bnd, Tn[c], 0))]
        nblk = Signal(range(4))

        cx = Signal(signed(YW + 2))
        cy = Signal(signed(YW + 2))
        cz = Signal(unsigned(p.T))
        it = Signal(range(p.ITER + 1))
        busy = Signal()
        angles = Array(Const(round(np.arctan(2.0 ** -i) / (2 * np.pi) * 2 ** p.T), unsigned(p.T))
                       for i in range(p.ITER))
        ang = Signal(unsigned(p.T))
        nang = Signal(range(2))
        f1 = Signal(unsigned(24))            # f_k-1
        f2 = Signal(unsigned(24))            # f_k-2
        nf = Signal(range(3))
        m.d.sync += [self.f_valid.eq(0), self.r_valid.eq(0)]

        with m.If(self.x_valid):
            m.d.sync += k.eq(Mux(k == N - 1, 0, k + 1))
            with m.If((k == H - 1) | (k == N - 1)):
                for c in "iq":
                    P1, P2, P3 = P[c]
                    m.d.sync += [P1.eq(P2 + Tg[c] + (H - 1) * Sg[c]),
                                 P2.eq(P3 + (2 * H + 1) * Sg[c] - Tg[c]),
                                 P3.eq((H + 1) * Sg[c] - Tg[c]),
                                 S[c].eq(0), T[c].eq(0)]
                with m.If(nblk < 3):
                    m.d.sync += nblk.eq(nblk + 1)
                with m.Else():
                    y = {}
                    for c in "iq":
                        y[c] = Signal(signed(YW), name=f"y{c}")
                        m.d.comb += y[c].eq(P[c][0] + Tg[c] - Sg[c])
                    with m.If(y["i"] < 0):
                        m.d.sync += [cx.eq(-y["i"]), cy.eq(-y["q"]), cz.eq(1 << (p.T - 1))]
                    with m.Else():
                        m.d.sync += [cx.eq(y["i"]), cy.eq(y["q"]), cz.eq(0)]
                    m.d.sync += [busy.eq(1), it.eq(0)]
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
                m.d.sync += ang.eq(znew)
                with m.If(nang == 0):
                    m.d.sync += nang.eq(1)
                with m.Else():
                    d = Signal(signed(p.T))
                    m.d.comb += d.eq((znew - ang).as_signed())
                    f = Signal(unsigned(24))
                    m.d.comb += f.eq((int(F0) << p.FQ) + ((d * 100) >> (p.T - p.FQ)))
                    m.d.sync += [self.f_out.eq(f), self.f_valid.eq(1), f1.eq(f), f2.eq(f1)]
                    with m.If(nf < 2):
                        m.d.sync += nf.eq(nf + 1)
                    with m.Else():
                        dr = Signal(signed(25))
                        m.d.comb += dr.eq(f - f2)
                        m.d.sync += [self.r_out.eq(dr * 50), self.r_valid.eq(1)]
        return m
