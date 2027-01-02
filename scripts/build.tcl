# build.tcl - Phase 7: build the bitstream for the Nexys A7-100T, start to finish.
#
# Run from the repo root:   scripts\build.bat
#   (or: vivado -mode batch -source scripts/build.tcl)
#
# Steps: create project -> add RTL, weight files, constraints -> synthesis ->
#        implementation (place + route) -> bitstream -> reports
# Output:
#   build/vivado/cnn_accel.xpr                       the project (open it in the GUI to explore)
#   build/vivado/cnn_accel.runs/impl_1/board_top.bit the bitstream
#   build/vivado/reports/*.rpt                        utilization + timing reports

set root   [file normalize [file join [file dirname [info script]] ..]]
set proj   [file join $root build vivado]
set report [file join $proj reports]
set part   xc7a100tcsg324-1

file mkdir $report
create_project -force cnn_accel $proj -part $part

# ---------------- sources ----------------
# The package first, then the modules (update_compile_order also sorts this out)
set rtl {
    cnn_params_pkg.sv mac_lane.sv requant.sv rom_sync.sv ram_sdp.sv
    pool2x2.sv mac_engine.sv cnn_top.sv uart_rx.sv uart_tx.sv board_top.sv
}
foreach f $rtl { add_files -norecurse [file join $root rtl $f] }

# Weight/bias ROM contents. Added to the project so $readmemh("weights_p8.mem")
# in rom_sync.sv finds them by file name during synthesis.
add_files -norecurse [file join $root mem weights weights_p8.mem]
add_files -norecurse [file join $root mem weights biases_p8.mem]

add_files -fileset constrs_1 -norecurse [file join $root constraints nexys_a7.xdc]

set_property top board_top [current_fileset]
update_compile_order -fileset sources_1

# ---------------- synthesis ----------------
puts "\n==== SYNTHESIS ===="
launch_runs synth_1 -jobs 8
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] != "100%"} {
    puts "ERROR: synthesis failed - see $proj/cnn_accel.runs/synth_1/runme.log"
    exit 1
}

# ---------------- implementation + bitstream ----------------
puts "\n==== IMPLEMENTATION + BITSTREAM ===="
launch_runs impl_1 -to_step write_bitstream -jobs 8
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] != "100%"} {
    puts "ERROR: implementation failed - see $proj/cnn_accel.runs/impl_1/runme.log"
    exit 1
}

# ---------------- reports ----------------
open_run impl_1
report_utilization                -file [file join $report utilization.rpt]
report_utilization -hierarchical  -file [file join $report utilization_hier.rpt]
report_timing_summary -max_paths 10 -file [file join $report timing_summary.rpt]
report_drc                        -file [file join $report drc.rpt]

set util [report_utilization -return_string]
proc grab {text label} {
    if {[regexp "\\|\\s*${label}\\*?\\s*\\|\\s*(\[0-9.\]+)\\s*\\|" $text -> v]} { return $v }
    return "?"
}
set wns [get_property SLACK [lindex [get_timing_paths -max_paths 1 -nworst 1 -setup] 0]]
set whs [get_property SLACK [lindex [get_timing_paths -max_paths 1 -nworst 1 -hold]  0]]

puts ""
puts "================ BUILD SUMMARY ================"
puts "Slice LUTs      : [grab $util {Slice LUTs}]"
puts "Slice Registers : [grab $util {Slice Registers}]"
puts "Block RAM Tiles : [grab $util {Block RAM Tile}]   (reference design: 124.5)"
puts "DSPs            : [grab $util {DSPs}]   (reference design: 166)"
puts "Setup WNS       : $wns ns   (must be >= 0 to meet 100 MHz)"
puts "Hold  WHS       : $whs ns   (must be >= 0)"
puts "Bitstream       : $proj/cnn_accel.runs/impl_1/board_top.bit"
puts "Reports         : $report"
puts "==============================================="
if {$wns < 0 || $whs < 0} {
    puts "WARNING: TIMING NOT MET - open reports/timing_summary.rpt"
}
