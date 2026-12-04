#!/bin/sh
# OpenSTA without read_vcd: replace it by per-net activities from the VCD
tcl=$4
vcd=$(grep read_vcd $tcl | awk '{print $NF}')
/usr/local/bin/python vcd_activity.py $vcd $tcl.act --per-clock 156.25e-6
sed "s#^read_vcd .*#source $tcl.act#" $tcl > $tcl.2
exec /opt/eda/bin/sta -no_init -no_splash -exit $tcl.2
