"""
Post-layout area and power of the phasor estimators (SkyWater 130 nm,
OpenROAD place and route), following the NEWCAS flow:

  1. synthesis as in power.py (Yosys 0.38, sky130_fd_sc_hd);
  2. place and route with OpenROAD (layout.tcl): 40 % core utilization,
     power grid, placement, clock-tree synthesis, hold repair, global and
     detailed routing, OpenRCX extraction of the routed wires;
  3. gate-level simulation of the routed netlist (with clock-tree and hold
     buffers), outputs checked against the Amaranth design;
  4. OpenSTA power with that activity, the extracted SPEF and the propagated
     clock tree.
Typical corner, 25 C, 1.8 V; zero-delay simulation (no glitch power).

Usage: OPENROAD=... PLATFORM_DIR=... STA=... YOSYS=... ROCOF_W=3 \
       python hw/layout.py phasor1_B12_W3,phasorh_B12_W3,phasor_B12_W3
"""
import os
import re
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import power
import int_models as I
import signals as S
from verify import simulate

OPENROAD = os.environ.get("OPENROAD", "openroad")
PLATFORM_DIR = os.environ["PLATFORM_DIR"]


def place_and_route(tag):
    # OpenROAD's router cannot route assigns: a constant becomes a tie cell,
    # a plain connection becomes a buffer
    src = open(os.path.join(HERE, f"build/{tag}_gl.v")).read()
    k = [0]

    def repl(m):
        k[0] += 1
        lhs, rhs = m.group(1).strip(), m.group(2).strip()
        if rhs in ("1'b0", "1'h0"):
            return f"  sky130_fd_sc_hd__conb_1 _tie{k[0]}_ (.LO({lhs}));"
        if rhs in ("1'b1", "1'h1"):
            return f"  sky130_fd_sc_hd__conb_1 _tie{k[0]}_ (.HI({lhs}));"
        return f"  sky130_fd_sc_hd__buf_1 _abuf{k[0]}_ (.A({rhs}), .X({lhs}));"

    src = re.sub(r"^\s*assign\s+(.+?)\s*=\s*(.+?);\s*$", repl, src, flags=re.M)
    open(os.path.join(HERE, f"build/{tag}_gl_or.v"), "w").write(src)
    env = dict(os.environ, DESIGN=tag, PERIOD_NS=f"{power.PERIOD_NS:.3f}",
               PLATFORM_DIR=PLATFORM_DIR, QT_QPA_PLATFORM="offscreen")
    r = subprocess.run([OPENROAD, "-no_init", "-exit", "layout.tcl"], cwd=HERE, env=env,
                       capture_output=True, text=True, timeout=900)
    log = r.stdout + r.stderr
    with open(os.path.join(HERE, f"build/layout/{tag}.log"), "w") as f:
        f.write(log)
    if r.returncode:
        raise RuntimeError(log[-3000:])
    die = re.search(r"LAYOUT die_um ([\d.]+) x ([\d.]+)", log)
    cell_area = float(re.search(r"Design area ([\d.]+) u\^2", log).group(1))
    drc = int(re.search(r"LAYOUT drc_violations (\d+)", log).group(1))
    sv = re.search(r"LAYOUT slew_cap_violations (\d+) (\d+)", log)
    cts = re.search(r"Created (\d+) clock buffers", log)
    hold = re.search(r"Inserted (\d+) hold buffers", log)
    return dict(die=float(die.group(1)) * float(die.group(2)), cell_area=cell_area,
                viol=drc + int(sv.group(1)) + int(sv.group(2)),
                clkbuf=int(cts.group(1)) if cts else 0, holdbuf=int(hold.group(1)) if hold else 0)


def sta_power_spef(tag, ratio):
    tcl = f"""read_liberty {power.LIB}
read_verilog build/layout/{tag}_post.v
link_design top
create_clock -name clk -period {power.PERIOD_NS / ratio:.3f} [get_ports clk]
set_propagated_clock [all_clocks]
read_spef build/layout/{tag}.spef
read_vcd -scope tb/dut build/{tag}_post.vcd
report_power -digits 6 > build/layout/{tag}_power.txt
exit
"""
    with open(os.path.join(HERE, f"build/layout/{tag}_power.tcl"), "w") as f:
        f.write(tcl)
    power.run([power.STA, "-no_init", "-no_splash", "-exit", f"build/layout/{tag}_power.tcl"])
    txt = open(os.path.join(HERE, f"build/layout/{tag}_power.txt")).read()
    rows = {}
    for g in ("Sequential", "Combinational", "Clock", "Total"):
        m = re.search(rf"^{g}\s+([-\deE.+]+)\s+([-\deE.+]+)\s+([-\deE.+]+)\s+([-\deE.+]+)", txt, re.M)
        rows[g] = [float(v) for v in m.groups()] if m else [0.0] * 4
    return rows


def main():
    I.ROCOF_W = int(os.environ.get("ROCOF_W", 3))
    os.makedirs(os.path.join(HERE, "build/layout"), exist_ok=True)
    print("SkyWater 130 nm HD, tt, 25 C, 1.8 V; 6.4 kHz; OpenROAD place and route, OpenRCX parasitics,")
    print(f"propagated clock tree; activity from gate-level simulation of the routed netlist "
          f"({power.SIM_S} s, power from {power.DUMP_FROM} s).\n")
    print(f"{'variant':<16}{'cells um2':>10}{'die um2':>9}{'clkbuf':>7}{'holdbuf':>8}{'viol':>5}"
          f"{'leak nW':>9}{'total nW':>10}{'clock nW':>9}  gl==rtl", flush=True)
    for tag in sys.argv[1].split(","):
        name, b = tag.split("_")[:2]
        B = int(b[1:])
        dut = power.make(name, B)
        power.synth(tag, dut)
        lay = place_and_route(tag)
        shutil.copy(os.path.join(HERE, f"build/layout/{tag}_post.v"),
                    os.path.join(HERE, f"build/{tag}_post_gl.v"))
        rng = np.random.default_rng(7)
        _, x, *_ = S.steady(50.2, power.SIM_S, phase=0.3)
        q = S.quantise(x, B, noise_rms=0.001, rng=rng)
        ratio = getattr(dut, "ratio", 1)
        gl = power.gate_sim(f"{tag}_post", B, q, ratio)
        fo, ro = simulate(power.make(name, B), q, max_tail=0)
        same = gl[0] == fo[:len(gl[0])] and gl[1] == ro[:len(gl[1])] and len(gl[0]) > 5
        pw = sta_power_spef(tag, ratio)
        print(f"{tag:<16}{lay['cell_area']:>10.0f}{lay['die']:>9.0f}{lay['clkbuf']:>7}{lay['holdbuf']:>8}"
              f"{lay['viol']:>5}{pw['Total'][2] * 1e9:>9.2f}{pw['Total'][3] * 1e9:>10.2f}"
              f"{pw['Clock'][3] * 1e9:>9.2f}  {'yes' if same else 'NO'} ({len(gl[0])} f)", flush=True)


if __name__ == "__main__":
    main()
