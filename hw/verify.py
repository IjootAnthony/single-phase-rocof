"""
Bit-exact verification: Amaranth simulation vs integer models.

For each estimator and stimulus, every frequency output and every ROCOF
output of the hardware must equal the integer model's, in order.

Usage: python hw/verify.py [zc|fll|phasor|all]
"""
import os
import sys

import numpy as np
from amaranth.sim import Simulator

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import int_models as I
import signals as S


def simulate(dut, samples, max_tail=600):
    fo, ro = [], []

    ratio = getattr(dut, "ratio", 1)          # clocks per sample

    async def bench(ctx):
        for v in list(samples) + [0] * max_tail:
            ctx.set(dut.x, int(v))
            for j in range(ratio):
                ctx.set(dut.x_valid, 1 if j == 0 else 0)
                await ctx.tick()
                if ctx.get(dut.f_valid):
                    fo.append(ctx.get(dut.f_out))
                if ctx.get(dut.r_valid):
                    ro.append(ctx.get(dut.r_out))
        # idle clocks (no new samples) so that pending computations finish
        ctx.set(dut.x_valid, 0)
        for _ in range(200):
            await ctx.tick()
            if ctx.get(dut.f_valid):
                fo.append(ctx.get(dut.f_out))
            if ctx.get(dut.r_valid):
                ro.append(ctx.get(dut.r_out))

    sim = Simulator(dut)
    sim.add_clock(1 / (S.FS * ratio))
    sim.add_testbench(bench)
    sim.run()
    return fo, ro


def stimuli(B, rng):
    q = lambda x, n=0.001: S.quantise(x, B, noise_rms=n, rng=rng)
    top = 1 << (B - 1)
    return {
        "steady 48 Hz": q(S.steady(48.0, 1.2)[1]),
        "steady 52 Hz": q(S.steady(52.0, 1.2)[1]),
        "ramp +1 Hz/s": q(S.ramp(1.0, 49.0, 50.0, pre=0.4, post=0.2)[1]),
        "modulation 2 Hz": q(S.modulation(2.0, duration=1.2)[1]),
        "harmonic 3rd 1%": q(S.harmonic(3, 0.01, duration=1.0)[1]),
        "noisy 20% (frequent crossings)": q(S.steady(50.0, 0.8)[1], n=0.2),
        "random full scale": rng.integers(-top, top, 3000),
        "clipped 1.6 pu": q(1.6 * S.steady(50.3, 0.8)[1]),
    }


def run_one(name, make_dut, model, B):
    rng = np.random.default_rng(1)
    ok_all = True
    for sname, xs in stimuli(B, rng).items():
        dut = make_dut()
        fo, ro = simulate(dut, xs)
        fm, rm = model(list(xs) + [0] * 600)      # same padded stream as the bench
        ok = fo == fm and ro == rm
        ok_all &= ok
        first = next((i for i, (a, b) in enumerate(zip(fo, fm)) if a != b), None)
        print(f"{name:<7} B={B:<3} {sname:<32} f {len(fo):>3} r {len(ro):>3}  "
              f"{'PASS' if ok else 'FAIL'}"
              + ("" if ok else f"  (hw {len(fo)}/{len(ro)} vs model {len(fm)}/{len(rm)}, first f mismatch {first})"))
    return ok_all


def zc_case(B):
    from zc_hw import ZCEstimator
    p = I.ZCParams(G=2, F=8)
    def model(xs):
        recs = I.zc_int(xs, p)
        to_s = lambda v: v - (1 << 24) if v >= 1 << 23 else v
        return [r[3] for r in recs], [to_s(r[4] & ((1 << 24) - 1)) for r in recs if r[4] is not None]
    return run_one("zc", lambda: ZCEstimator(B, p), model, B)


def phasor_case(B):
    from phasor_hw import PhasorEstimator
    p = I.PhasorParams(L=10, T=16, ITER=14)
    def model(xs):
        recs = I.phasor_int(xs, p)
        to_s = lambda v: v - (1 << 24) if v >= 1 << 23 else v
        return [r[1] for r in recs], [to_s(r[2] & ((1 << 24) - 1)) for r in recs if r[2] is not None]
    return run_one("phasor", lambda: PhasorEstimator(B, p), model, B)


def phasor_half_case(B):
    from phasor_half_hw import PhasorHalfEstimator
    p = I.PhasorHalfParams()
    def model(xs):
        recs = I.phasor_half_int(xs, p)
        to_s = lambda v: v - (1 << 24) if v >= 1 << 23 else v
        return [r[1] for r in recs], [to_s(r[2] & ((1 << 24) - 1)) for r in recs if r[2] is not None]
    return run_one("phasorh", lambda: PhasorHalfEstimator(B, p), model, B)


def phasor1_case(B):
    from phasor1_hw import Phasor1Estimator
    p = I.Phasor1Params()
    def model(xs):
        recs = I.phasor1_int(xs, p)
        to_s = lambda v: v - (1 << 24) if v >= 1 << 23 else v
        return [r[1] for r in recs], [to_s(r[2] & ((1 << 24) - 1)) for r in recs if r[2] is not None]
    return run_one("phasor1", lambda: Phasor1Estimator(B, p), model, B)


def fll_case(B):
    from fll_hw import FLLEstimator
    p = I.FLLParams(A=15, C=24, R=16)
    def model(xs):
        recs = I.fll_int(xs, p.A - B + 1, p)
        to_s = lambda v: v - (1 << 24) if v >= 1 << 23 else v
        return [r[1] for r in recs], [to_s(r[2] & ((1 << 24) - 1)) for r in recs if r[2] is not None]
    return run_one("fll", lambda: FLLEstimator(B, p), model, B)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    I.ROCOF_W = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    ok = True
    if which in ("zc", "all"):
        for B in (10, 12):
            ok &= zc_case(B)
    if which in ("phasor", "all"):
        for B in (10, 12):
            ok &= phasor_case(B)
    if which in ("phasorh", "all"):
        for B in (10, 12):
            ok &= phasor_half_case(B)
    if which in ("phasor1", "all"):
        for B in (10, 12):
            ok &= phasor1_case(B)
    if which in ("fll", "all"):
        for B in (10, 12):
            ok &= fll_case(B)
    print("\nALL PASS" if ok else "\nFAILURES FOUND")
