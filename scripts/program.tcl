# program.tcl - load the bitstream onto the Nexys A7 over USB (JTAG).
# Run from the repo root:   scripts\program.bat
# The board must be plugged in and switched on. This is temporary: the FPGA
# forgets the design when powered off (program again after a power cycle).

set root [file normalize [file join [file dirname [info script]] ..]]
set bit  [file join $root build vivado cnn_accel.runs impl_1 board_top.bit]
if {![file exists $bit]} {
    puts "ERROR: $bit not found - run scripts\\build.bat first"
    exit 1
}

open_hw_manager
connect_hw_server -allow_non_jtag
open_hw_target
set dev [lindex [get_hw_devices xc7a100t*] 0]
if {$dev == ""} {
    puts "ERROR: no xc7a100t found - is the board plugged in and switched on?"
    exit 1
}
current_hw_device $dev
set_property PROGRAM.FILE $bit $dev
program_hw_devices $dev
puts "\nProgrammed $dev with $bit"
close_hw_manager
