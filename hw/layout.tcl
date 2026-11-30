# Place and route one estimator variant in SkyWater 130 nm (sky130_fd_sc_hd)
# with OpenROAD, following the sky130hd platform settings of
# OpenROAD-flow-scripts. Inputs come from environment variables:
#   PLATFORM_DIR  sky130hd platform directory (LEF, Liberty, Tcl snippets)
#   DESIGN        variant name; reads build/$DESIGN_gl.v
#   PERIOD_NS     clock period (6.4 kHz sample clock)
# Outputs in build/layout/: routed DEF, post-layout netlist (physical-only
# cells removed) and SPEF from OpenRCX extraction of the routed wires.

set P $::env(PLATFORM_DIR)
set D $::env(DESIGN)
set OUT build/layout
file mkdir $OUT
set ::env(TAP_CELL_NAME) sky130_fd_sc_hd__tapvpwrvgnd_1
set ::env(MIN_ROUTING_LAYER) met1
set ::env(MIN_CLK_ROUTING_LAYER) met3
set ::env(MAX_ROUTING_LAYER) met5

set_thread_count 2
read_lef $P/lef/sky130_fd_sc_hd.tlef
read_lef $P/lef/sky130_fd_sc_hd_merged.lef
read_liberty $P/lib/sky130_fd_sc_hd__tt_025C_1v80.lib
read_verilog build/${D}_gl_or.v
link_design top

create_clock -name clk -period $::env(PERIOD_NS) [get_ports clk]
set_input_delay 0 -clock clk [delete_from_list [all_inputs] [get_ports clk]]
set_output_delay 0 -clock clk [all_outputs]

set dont_use {sky130_fd_sc_hd__probe_* sky130_fd_sc_hd__lpflow_*}
set_dont_use $dont_use

# Floorplan
initialize_floorplan -utilization 40 -aspect_ratio 1 -core_space 4 -site unithd
source $P/make_tracks.tcl
place_pins -hor_layers met3 -ver_layers met2
source $P/tapcell.tcl
source $P/pdn.tcl
pdngen

# Placement
source $P/setRC.tcl
global_placement -density 0.60
estimate_parasitics -placement
repair_design
detailed_placement

# Clock tree
# Clock buffers: CTS_ROOT and CTS_BUFS (default: small buffers, enough for a
# 12 kHz clock within the library slew and capacitance limits).
set cts_root [expr {[info exists ::env(CTS_ROOT)] ? $::env(CTS_ROOT) : "sky130_fd_sc_hd__clkbuf_4"}]
set cts_bufs [expr {[info exists ::env(CTS_BUFS)] ? $::env(CTS_BUFS) : "sky130_fd_sc_hd__clkbuf_1 sky130_fd_sc_hd__clkbuf_2 sky130_fd_sc_hd__clkbuf_4"}]
clock_tree_synthesis -root_buf $cts_root -buf_list $cts_bufs
set_propagated_clock [all_clocks]
estimate_parasitics -placement
repair_timing -hold
detailed_placement
check_placement

# Routing
source $P/fastroute.tcl
global_route
detailed_route -output_drc $OUT/${D}_drc.rpt -verbose 0
filler_placement {sky130_fd_sc_hd__fill_1 sky130_fd_sc_hd__fill_2 sky130_fd_sc_hd__fill_4 sky130_fd_sc_hd__fill_8}

# Extraction from routed wires
define_process_corner -ext_model_index 0 X
extract_parasitics -ext_model_file $P/rcx_patterns.rules
write_spef $OUT/${D}.spef
write_def $OUT/${D}.def
write_verilog -remove_cells {sky130_fd_sc_hd__tapvpwrvgnd_1 sky130_fd_sc_hd__fill_1 sky130_fd_sc_hd__fill_2 sky130_fd_sc_hd__fill_4 sky130_fd_sc_hd__fill_8 sky130_fd_sc_hd__decap_*} $OUT/${D}_post.v

# Report
set die [ord::get_die_area]
set core [ord::get_core_area]
puts "LAYOUT die_um [lindex $die 2] x [lindex $die 3]"
report_design_area
report_clock_skew
estimate_parasitics -placement
set slew_v [sta::max_slew_violation_count]
set cap_v [sta::max_capacitance_violation_count]
puts "LAYOUT slew_cap_violations $slew_v $cap_v"
set n_drc 0
if {[file exists $OUT/${D}_drc.rpt]} {
    set fh [open $OUT/${D}_drc.rpt]; set n_drc [regexp -all {violation type} [read $fh]]; close $fh
}
puts "LAYOUT drc_violations $n_drc"
exit
