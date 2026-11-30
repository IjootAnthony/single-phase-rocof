"""
Hardware processing delay: time from the input sample that completes an
estimate (the model record's sample index n) to the clock on which the
hardware raises f_valid / r_valid. Added to the algorithmic latency.

Usage: python hw/proc_delay.py [ROCOF_W]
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

I.ROCOF_W = int(sys.argv[1]) if len(sys.argv) > 1 else 3


def valid_times(dut, samples):
    """Sample-time (in samples, fractional for ratio > 1) of each f/r valid."""
    ratio = getattr(dut, "ratio", 1)
    tf, tr = [], []

    async def bench(ctx):
        for n, v in enumerate(samples):
            ctx.set(dut.x, int(v))
            for j in range(ratio):
                ctx.set(dut.x_valid, 1 if j == 0 else 0)
                await ctx.tick()
                if ctx.get(dut.f_valid):
                    tf.append(n + (j + 1) / ratio)
                if ctx.get(dut.r_valid):
                    tr.append(n + (j + 1) / ratio)

    sim = Simulator(dut)
    sim.add_clock(1 / (S.FS * ratio))
    sim.add_testbench(bench)
    sim.run()
    return tf, tr


def main():
    from zc_hw import ZCEstimator
    from phasor_hw import PhasorEstimator
    from fll_hw import FLLEstimator
    from phasor_half_hw import PhasorHalfEstimator
    from phasor1_hw import Phasor1Estimator
    B = 12
    rng = np.random.default_rng(5)
    q = S.quantise(S.steady(50.3, 0.4)[1], B, noise_rms=0.001, rng=rng)
    cases = {
        "zc": (ZCEstimator(B, I.ZCParams(G=2, F=8)),
               I.zc_int(q, I.ZCParams(G=2, F=8))),
        "phasor": (PhasorEstimator(B, I.PhasorParams(L=10, T=16, ITER=14)),
                   I.phasor_int(q, I.PhasorParams(L=10, T=16, ITER=14))),
        "phasorh": (PhasorHalfEstimator(B, I.PhasorHalfParams()),
                    I.phasor_half_int(q, I.PhasorHalfParams())),
        "phasor1": (Phasor1Estimator(B, I.Phasor1Params()),
                    I.phasor1_int(q, I.Phasor1Params())),
        "fll": (FLLEstimator(B, I.FLLParams(A=15, C=24, R=16)),
                I.fll_int(q, 15 - B + 1, I.FLLParams(A=15, C=24, R=16))),
    }
    print(f"Processing delay after the completing sample (ROCOF fit {I.ROCOF_W} cycles), 6.4 kHz samples")
    for name, (dut, recs) in cases.items():
        tf, tr = valid_times(dut, q)
        ns = [r[0] for r in recs]
        nr = [r[0] for r in recs if r[-1] is not None]     # records that carry a ROCOF
        df = max(a - b for a, b in zip(tf, ns))
        dr = max(a - b for a, b in zip(tr, nr))
        print(f"  {name:<7} frequency {df:6.2f} samples = {df / S.FS * 1e3:5.2f} ms   "
              f"ROCOF {dr:6.2f} samples = {dr / S.FS * 1e3:5.2f} ms")


if __name__ == "__main__":
    main()
