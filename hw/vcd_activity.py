"""
Per-net switching activity from a gate-level VCD, written as OpenSTA
set_power_activity commands, for OpenSTA builds without read_vcd. For every
net bit under the dumped scope: toggle density (transitions per second, or
per clock period with --per-clock PERIOD_S) and duty (fraction of time at 1),
counted from the first dump to the last time stamp.

Usage: python vcd_activity.py in.vcd out.tcl [--per-clock PERIOD_S]
"""
import sys


def parse(path):
    ids, depth = {}, 0
    with open(path) as f:
        for line in f:
            if line.startswith("$scope"):
                depth += 1
            elif line.startswith("$upscope"):
                depth -= 1
            elif line.startswith("$var") and depth == 2:   # nets of tb.dut only
                p = line.split()
                width, code, name = int(p[2]), p[3], p[4]
                ids.setdefault(code, []).append((name, width))
            elif line.startswith("$enddefinitions"):
                break
        t, t_first = 0, None
        state = {}   # (code) -> current value string
        tog, high, last_t = {}, {}, {}

        def update(code, val):
            if code not in ids:
                return
            old = state.get(code)
            width = ids[code][0][1]
            val = val.rjust(width, val[0] if val[0] in "xz" else "0")
            if old is not None:
                for i in range(width):
                    if old[i] != val[i] and old[i] in "01" and val[i] in "01":
                        tog[code][i] += 1
            else:
                tog[code] = [0] * width
                high[code] = [0] * width
                last_t[code] = t
            dt = t - last_t[code]
            if old is not None and dt:
                for i in range(width):
                    if old[i] == "1":
                        high[code][i] += dt
            last_t[code] = t
            state[code] = val

        for line in f:
            c = line[0]
            if c == "#":
                t = int(line[1:])
                if t_first is None:
                    t_first = t
            elif c in "01xz":
                update(line[1:].strip(), c)
            elif c == "b":
                v, code = line[1:].split()
                update(code, v)
        t_end = t
        for code in state:
            dt = t_end - last_t[code]
            for i in range(len(state[code])):
                if state[code][i] == "1":
                    high[code][i] += dt
    return ids, tog, high, (t_end - t_first) * 1e-12


def main():
    vcd, out = sys.argv[1], sys.argv[2]
    per = float(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[3] == "--per-clock" else None
    ids, tog, high, T = parse(vcd)
    n = 0
    with open(out, "w") as f:
        f.write("proc act {net a d} {\n  set ps {}\n"
                "  foreach p [get_pins -quiet -of_objects [get_nets -quiet $net]] { lappend ps [get_full_name $p] }\n"
                "  if {[llength $ps]} { set_power_activity -pins $ps -activity $a -duty $d }\n}\n")
        for code, vars_ in ids.items():
            if code not in tog:
                continue
            for name, width in vars_:
                if name in ("clk",):
                    continue
                for i in range(width):
                    bit = width - 1 - i
                    net = name if width == 1 else f"{name}[{bit}]"
                    dens = tog[code][i] / T
                    act = dens * per if per else dens
                    duty = high[code][i] * 1e-12 / T
                    f.write(f"act {{{net}}} {act:.6g} {duty:.4f}\n")
                    n += 1
    print(f"{n} net bits over {T:.4f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
