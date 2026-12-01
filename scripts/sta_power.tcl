# sta_power.tcl — activity-driven post-layout power at the NOMINAL tt corner.
#
# Replaces the flow's vectorless power estimate (which OpenLane reports at the
# max_ff_n40C_1v95 corner with default toggle rates) with real switching
# activity from gate-level simulation of PhysioNet reference sequences
# (rtl/tb/tb_gl_power.v), analyzed at nom SPEF + tt_025C_1v80 liberty.
#
# Driven by scripts/run_gl_power.sh via env vars:
#   TOP       top module name            RUN_DIR  hardware/runs/<dp>/ppa
#   LIB_TT    tt_025C_1v80 liberty path  VCD      GLS activity dump
#
# Everything goes to stdout; the shell captures it into the report file.
# report_power runs twice — vectorless and VCD-annotated at the SAME corner —
# so the vectorless-vs-activity delta is measured, not assumed.

set top     $::env(TOP)
set run_dir $::env(RUN_DIR)

read_liberty $::env(LIB_TT)
read_verilog $run_dir/final/nl/$top.nl.v
link_design $top
read_sdc  [lindex [glob $run_dir/final/sdc/*.sdc] 0]
read_spef [lindex [glob $run_dir/final/spef/nom/*.nom.spef] 0]

puts "==== vectorless @ nom_tt_025C_1v80 (OpenSTA default activity) ===="
report_power

read_power_activities -scope tb_gl_power/dut -vcd $::env(VCD)

puts ""
puts "==== activity-annotated @ nom_tt_025C_1v80 (GLS VCD) ===="
#report_activity_annotation
report_power
exit
