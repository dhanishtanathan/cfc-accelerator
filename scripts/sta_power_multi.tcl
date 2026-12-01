# sta_power_multi.tcl — per-sequence activity-driven power at nom tt_025C_1v80.
#
# R3 workload characterization: one OpenSTA session annotates the SAME
# post-layout netlist with each per-sequence GLS VCD in turn and reports
# power after every annotation, so the workload-to-workload power spread is
# measured without re-reading libraries/netlist/SPEF 16 times.
#
# Driven by scripts/run_gl_power_multi.sh via env vars:
#   TOP       top module name            RUN_DIR   hardware/runs/<dp>/ppa
#   LIB_TT    tt_025C_1v80 liberty path  VCD_LIST  space-separated pin-VCDs
#
# Output format (parsed by scripts/summarize_power_multi.py):
#   "==== vectorless ... ===="  then one "==== seq <k> ... ====" per sequence.

set top     $::env(TOP)
set run_dir $::env(RUN_DIR)

read_liberty $::env(LIB_TT)
read_verilog $run_dir/final/nl/$top.nl.v
link_design $top
read_sdc  [lindex [glob $run_dir/final/sdc/*.sdc] 0]
read_spef [lindex [glob $run_dir/final/spef/nom/*.nom.spef] 0]

puts "==== vectorless @ nom_tt_025C_1v80 (OpenSTA default activity) ===="
report_power

foreach vcd [split $::env(VCD_LIST) " "] {
    if {$vcd eq ""} { continue }
    read_power_activities -scope tb_gl_power/dut -vcd $vcd
    puts ""
    puts "==== seq [file tail $vcd] activity-annotated @ nom_tt_025C_1v80 ===="
    report_power
}
exit
