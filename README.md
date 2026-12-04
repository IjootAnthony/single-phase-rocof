# Single-phase frequency and ROCOF estimators for low-power hardware

Code and data for the paper *Single-Phase Frequency and ROCOF Estimators for
Low-Power Hardware: Meeting the P-Class Latency of IEC/IEEE 60255-118-1*
(A. Ijoot, Makerere University), submitted to IEEE ISIE 2027.

Five single-phase estimators, each as a bit-exact integer model (the
specification) and an Amaranth hardware generator verified against it:

| Design | Model | Hardware |
|---|---|---|
| Zero crossing (ZC) | `int_models.zc_int` | `hw/zc_hw.py` |
| Phasor, P-class two-cycle filter (PH) | `int_models.phasor_int` | `hw/phasor_hw.py` |
| SOGI frequency-locked loop (FLL) | `int_models.fll_int` | `hw/fll_hw.py` |
| Two-cycle filter, half-cycle angle differencing (PH/2) | `int_models.phasor_half_int` | `hw/phasor_half_hw.py` |
| One-cycle triangular filter, one-cycle differencing, DC blocker (PH1) | `int_models.phasor1_int` | `hw/phasor1_hw.py` |

## Layout

- `signals.py`: test signals of IEC/IEEE 60255-118-1:2018 (phase-A signal, zero initial
  phase; steady-state and harmonic tests 0.6 s settling + 5 s measured) and the ADC model
- `evaluate.py`, `compliance.py`: accuracy limits, step response time
  (equivalent-time sampling) and reporting latency
- `estimators.py`: floating-point reference estimators (incl. e-IpDFT)
- `exp5_full.py`: float estimators against the full test set
- `exp6_int_full.py`: integer models against the full P- or M-class set
- `exp8_design_space.py`: phasor filter length x differencing baseline
- `exp9_fll_sweep.py`: FLL gain and averaging sweep
- `exp11_dc_offset.py`: DC offset at the input
- `exp12_timing.py`: sample-clock error, jitter and counter misalignment
- `exp13_rte.py`: real 90 kV recordings from the RTE fault database
- `exp14_seeds.py`, `exp14_summary.py`: worst P-class margin over many noise seeds, with
  optional DC offset and sample-clock error (combined front-end case)
- `exp15_robustness.py`: harmonics on an off-nominal fundamental; initial-phase sweep
- `exp16_latency_long.py`: latency of every report over 60 s runs
- `tools/extract_rte.py`: extracts 30 records from the RTE `DATA_S.npz` into `data/rte_sample.npz`
- `hw/layout.py`, `hw/layout.tcl`: OpenROAD place and route (optional)
- `hw/verify.py`: bit-exact check of every generator against its model
- `hw/power.py`: Yosys synthesis to SkyWater 130 nm HD, gate-level
  simulation (Icarus), power from switching activity (OpenSTA)
- `hw/vcd_activity.py`: per-net activity from a VCD for OpenSTA builds without `read_vcd`
  (used only for the relative 13-bit PH1 figure)
- `hw/proc_delay.py`: hardware processing time after the last sample
- `results/`: outputs of every experiment
- `paper/`: `make_tables.py`, `make_figures.py` and `make_ripple_fig.py` build the
  results tables and figures from `results/`

## Reproducing the paper

Tested with Python 3.13, numpy, scipy, matplotlib, Amaranth 0.5, Yosys 0.38
(litex-hub), Icarus Verilog 12, OpenSTA.

| Paper item | Command | Output |
|---|---|---|
| Table III (design space) | `python exp8_design_space.py tri2,tri1,box1` | `results/exp8_*.txt` |
| Table IV (P-class results) | `NOISE=0.0005 python exp6_int_full.py P 10,11,12` | `results/exp6_int_P_63dB*.txt` |
| Table V (FLL sweep) | `python exp9_fll_sweep.py 46,92,184,368` | `results/exp9_fll_*.txt` |
| Fig. 4 (bits) | `NOISE=0 python exp6_int_full.py P 8,10,11,12` and the 63 dB runs | `paper/fig_accuracy.pdf` |
| Fig. 1 (image error) | `python paper/make_ripple_fig.py` | `results/exp10_ripple.txt` |
| DC offset | `python exp11_dc_offset.py zc,phasor,phasorh,phasor1,fll 0.005,0.01` | `results/exp11_dc_offset.txt` |
| Timing imperfections | `python exp12_timing.py` | `results/exp12_timing.txt` |
| Real recordings | `python tools/extract_rte.py <DATA_S.npz>` then `python exp13_rte.py` | `results/exp13_rte.txt` |
| Noise trials | `BITS=12 DESIGNS=PH/2 START=0 python exp14_seeds.py 500 > results/seeds/b12_63_PH2_0.txt` (and likewise for PH1, `BITS=13`, `NOISE=0.00035` for 66 dB, `DC=0.01 PPM=20` or `PPM=10` for the combined case), then `python exp14_summary.py results/seeds/*.txt` | `results/exp14_seeds.txt` |
| Robustness | `python exp15_robustness.py` | `results/exp15_robustness.txt` |
| Long latency run | `python exp16_latency_long.py` | `results/exp16_latency_long.txt` |
| Table VI (area, power) | `ROCOF_W=3 SYNTH=1 SIM_S=0.3 DUMP_FROM=0.2 python hw/power.py <variant>` | `results/hw_power_*.txt` |
| Processing delay | `python hw/proc_delay.py 3` | `results/hw_proc_delay.txt` |
| Bit-exact check | `python hw/verify.py all 3` | 16 stimulus sets x 2 widths per design |

Then `cd paper; python make_tables.py; python make_figures.py` rebuilds every
table and figure from `results/`, so no number in the paper is typed by hand. Variants are named `<design>_B<bits>[_W3]` with design one of
`zc`, `phasor`, `phasorh` (PH/2), `phasor1` (PH1), `fll`.

## Running

    pip install numpy scipy matplotlib amaranth
    python exp6_int_full.py P 12              # P class, 12-bit ADC
    python hw/verify.py all                   # bit-exact hardware check

`hw/power.py` needs Yosys, Icarus Verilog, OpenSTA and the Sky130 HD
liberty file and cell models in `hw/build/pdk/` (`sky130hd_tt.lib`,
`cells_sim.v`), taken from the SkyWater PDK.


The file `data/rte_sample.npz` is an extract of the RTE digital fault recording database (C. Presvôts and T. Prevost, RTE, 2024, https://github.com/rte-france/digital-fault-recording-database), used under the Open Database License (ODbL).
