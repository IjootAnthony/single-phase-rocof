"""
SkyWater 130 nm area and power of the three estimators.

Flow per variant (as in the NEWCAS work):
  1. Amaranth -> RTLIL -> Yosys, mapped to sky130_fd_sc_hd (tt, 25 C, 1.8 V).
  2. Icarus Verilog gate-level simulation at 6.4 kHz (one sample per clock)
     on a 50.2 Hz grid voltage with 0.1% noise; frequency and ROCOF outputs
     of the netlist are checked against the Amaranth simulation.
  3. OpenSTA power from the VCD activity.
Pre-layout, ideal clock, zero-delay simulation (no glitch power).

Usage: python hw/power.py [variant,variant,...]
"""
import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)

from amaranth.back import rtlil

import int_models as I
import signals as S
from verify import simulate

YOSYS = os.environ.get("YOSYS", "yowasp-yosys")
STA = os.environ.get("STA", "sta")
LIB = "build/pdk/sky130hd_tt.lib"
CELLS = "build/pdk/cells_sim.v"
DONT_USE = "sky130_fd_sc_hd__probe_* sky130_fd_sc_hd__lpflow_*"
PERIOD_NS = 1e9 / S.FS
SIM_S = float(os.environ.get("SIM_S", 0.6))           # seconds of input simulated
DUMP_FROM = float(os.environ.get("DUMP_FROM", 0.0))   # activity window start (s)


def make(name, B):
    if name == "zc":
        from zc_hw import ZCEstimator
        return ZCEstimator(B, I.ZCParams(G=2, F=8))
    if name == "phasor":
        from phasor_hw import PhasorEstimator
        return PhasorEstimator(B, I.PhasorParams(L=10, T=16, ITER=14))
    if name == "phasorh":
        from phasor_half_hw import PhasorHalfEstimator
        return PhasorHalfEstimator(B, I.PhasorHalfParams())
    if name == "phasor1":
        from phasor1_hw import Phasor1Estimator
        return Phasor1Estimator(B, I.Phasor1Params())
    if name == "fll":
        from fll_hw import FLLEstimator
        return FLLEstimator(B, I.FLLParams(A=15, C=24, R=16))
    raise ValueError(name)


VARIANTS = [("zc", 12), ("phasor", 12), ("phasorh", 12), ("fll", 12),
            ("zc", 10), ("phasor", 10), ("phasorh", 10), ("fll", 8),
            ("phasor1", 13), ("phasor1", 12), ("phasor1", 11), ("phasor1", 10)]


def run(cmd, timeout=3600):
    r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True, timeout=timeout)
    if r.returncode:
        raise RuntimeError(" ".join(cmd) + "\n" + r.stdout[-3000:] + r.stderr[-3000:])
    return r.stdout


def synth(tag, dut):
    il = rtlil.convert(dut, ports=dut.ports(), name="top")
    il_path = os.path.join(HERE, f"build/{tag}.il")
    gl_path = os.path.join(HERE, f"build/{tag}_gl.v")
    # reuse the netlist when the design is unchanged (synthesis of the FLL
    # takes ~5 min); SYNTH=1 forces a fresh run
    fresh = (os.environ.get("SYNTH") == "1" or not os.path.exists(gl_path)
             or not os.path.exists(il_path) or open(il_path).read() != il)
    if fresh:
        with open(il_path, "w") as f:
            f.write(il)
        _synth_run(tag)
    return _synth_stats(tag)


def synth_only(name, B):
    """Synthesis step on its own (python hw/power.py --synth tag)."""
    return synth(f"{name}_B{B}" + ("_W3" if I.ROCOF_W == 3 else ""), make(name, B))


def _synth_run(tag):
    script = (
        f"read_rtlil build/{tag}.il; synth -top top -flatten; "
        f"dfflibmap -liberty {LIB}; "
        f"abc -liberty {LIB} " + " ".join(f"-dont_use {c}" for c in DONT_USE.split()) + "; "
        "hilomap -singleton -hicell sky130_fd_sc_hd__conb_1 HI -locell sky130_fd_sc_hd__conb_1 LO; "
        "setundef -undriven -zero; opt_clean -purge; "
        f"tee -q -o build/{tag}_area.txt stat -liberty {LIB}; "
        f"write_verilog -noattr -noexpr -nohex -nodec build/{tag}_gl.v")
    run([YOSYS, "-q", "-p", script])
    # OpenSTA's Verilog reader does not accept "signed" on declarations
    gl = os.path.join(HERE, f"build/{tag}_gl.v")
    src = open(gl).read()
    open(gl, "w").write(re.sub(r"\b(input|output|wire|reg) signed\b", r"\1", src))


def _synth_stats(tag):
    txt = open(os.path.join(HERE, f"build/{tag}_area.txt")).read()
    area = float(re.search(r"Chip area for (?:top )?module '\\?top':\s*([\d.]+)", txt).group(1))
    # two stat formats: Yosys >= 0.4x "N <area> cells" / "N <area> <cell>",
    # Yosys 0.38 "Number of cells: N" / "<cell> N"
    mc = re.search(r"Number of cells:\s+(\d+)", txt) or re.search(r"(\d+)\s+\S+\s+cells", txt)
    cells = int(mc.group(1))
    ffs = sum(int(n) for n, _ in re.findall(r"(\d+)\s+[\d.E+]+\s+(sky130_fd_sc_hd__(?:df|edf|sdf)\w+)", txt))
    ffs += sum(int(n) for _, n in re.findall(r"(sky130_fd_sc_hd__(?:df|edf|sdf)\w+)\s+(\d+)\s*$", txt, re.M))
    return area, cells, ffs


def gate_sim(tag, B, samples, ratio=1):
    mask = (1 << B) - 1
    with open(os.path.join(HERE, f"build/{tag}_stim.hex"), "w") as f:
        for v in samples:
            f.write(f"{int(v) & mask:x}\n")
    half = PERIOD_NS / ratio / 2
    tb = f"""`timescale 1ns/1ps
module tb;
  reg clk = 0, rst = 1, x_valid = 0;
  reg [{B - 1}:0] x = 0;
  wire f_valid, r_valid;
  wire [23:0] f_out, r_out;
  reg [{B - 1}:0] mem [0:{len(samples) - 1}];
  integer i, j, fd;
  top dut(.clk(clk), .rst(rst), .x(x), .x_valid(x_valid), .f_valid(f_valid), .f_out(f_out),
          .r_valid(r_valid), .r_out(r_out));
  always #{half:.3f} clk = ~clk;
  initial begin
    $readmemh("build/{tag}_stim.hex", mem);
    fd = $fopen("build/{tag}_gl_out.txt", "w");
    $dumpfile("build/{tag}.vcd");
    @(negedge clk); @(negedge clk); rst = 0;
    for (i = 0; i < {len(samples)}; i = i + 1) begin
      if (i == {int(round(DUMP_FROM * S.FS))}) $dumpvars(0, tb.dut);
      x = mem[i];
      for (j = 0; j < {ratio}; j = j + 1) begin
        x_valid = (j == 0);
        @(posedge clk); #1;
        if (f_valid) begin $fdisplay(fd, "f %0d", f_out); $fflush(fd); end
        if (r_valid) $fdisplay(fd, "r %0d", $signed(r_out));
        @(negedge clk);
      end
    end
    $fclose(fd);
    $finish;
  end
endmodule
"""
    with open(os.path.join(HERE, f"build/{tag}_tb.v"), "w") as f:
        f.write(tb)
    run(["iverilog", "-g2012", "-o", f"build/{tag}_sim", f"build/{tag}_tb.v", f"build/{tag}_gl.v", CELLS])
    run(["vvp", "-n", f"build/{tag}_sim"])
    fo, ro = [], []
    for line in open(os.path.join(HERE, f"build/{tag}_gl_out.txt")):
        k, v = line.split()
        (fo if k == "f" else ro).append(int(v))
    return fo, ro


def sta_power(tag, ratio=1):
    tcl = f"""read_liberty {LIB}
read_verilog build/{tag}_gl.v
link_design top
create_clock -name clk -period {PERIOD_NS / ratio:.3f} [get_ports clk]
read_vcd -scope tb/dut build/{tag}.vcd
report_power -digits 6 > build/{tag}_power.txt
exit
"""
    with open(os.path.join(HERE, f"build/{tag}_power.tcl"), "w") as f:
        f.write(tcl)
    run([STA, "-no_init", "-no_splash", "-exit", f"build/{tag}_power.tcl"])
    txt = open(os.path.join(HERE, f"build/{tag}_power.txt")).read()
    rows = {}
    for g in ("Sequential", "Combinational", "Total"):
        mm = re.search(rf"^{g}\s+([-\deE.+]+)\s+([-\deE.+]+)\s+([-\deE.+]+)\s+([-\deE.+]+)", txt, re.M)
        rows[g] = [float(v) for v in mm.groups()]
    return rows


def main():
    I.ROCOF_W = int(os.environ.get("ROCOF_W", 10))      # 3: P-class ROCOF fit
    if len(sys.argv) > 2 and sys.argv[1] == "--synth":
        for tag in sys.argv[2].split(","):
            name, b = tag.split("_")[:2]
            print(tag, synth_only(name, int(b[1:])), flush=True)
        return
    only = sys.argv[1].split(",") if len(sys.argv) > 1 else None
    os.makedirs(os.path.join(HERE, "build"), exist_ok=True)
    print("SkyWater 130 nm HD, tt, 25 C, 1.8 V; clock = 6.4 kHz (zc, phasor), 51.2 kHz (fll, shared multiplier); pre-layout.")
    print(f"Activity: 50.2 Hz, 1 p.u., 0.1% noise, gate-level simulation of {SIM_S} s, power from "
          f"{DUMP_FROM} s on; outputs checked vs RTL. ROCOF fit {I.ROCOF_W} cycles.\n")
    print(f"{'variant':<12}{'area um2':>10}{'cells':>7}{'FFs':>6}{'leak nW':>9}{'total nW':>10}{'seq nW':>8}  gl==rtl")
    for name, B in VARIANTS:
        tag = f"{name}_B{B}" + ("_W3" if I.ROCOF_W == 3 else "")
        if only and tag not in only:
            continue
        rng = np.random.default_rng(7)
        t, x, *_ = S.steady(50.2, SIM_S, phase=0.3)   # stimulus of Table VI
        q = S.quantise(x, B, noise_rms=0.001, rng=rng)
        dut = make(name, B)
        area, cells, ffs = synth(tag, dut)
        ratio = getattr(dut, "ratio", 1)
        gl = gate_sim(tag, B, q, ratio)
        fo, ro = simulate(make(name, B), q, max_tail=0)
        same = gl[0] == fo[:len(gl[0])] and gl[1] == ro[:len(gl[1])] and len(gl[0]) > 5
        pw = sta_power(tag, ratio)
        print(f"{tag:<12}{area:>10.0f}{cells:>7}{ffs:>6}{pw['Total'][2]*1e9:>9.2f}"
              f"{pw['Total'][3]*1e9:>10.2f}{pw['Sequential'][3]*1e9:>8.2f}  "
              f"{'yes' if same else 'NO'} ({len(gl[0])} f, {len(gl[1])} r)", flush=True)


if __name__ == "__main__":
    main()
