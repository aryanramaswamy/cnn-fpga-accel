// hello_uvm.sv
// Smallest possible UVM test. Its only job is to prove that your simulator
// can find and run the UVM library. If this prints "UVM is working", you're set.

`timescale 1ns/1ps

// Pull in the UVM library: the package (classes) and the macros (`uvm_info etc.)
import uvm_pkg::*;
`include "uvm_macros.svh"

// A "test" is the top-level UVM class. Later, our real tests will build the
// whole testbench (drivers, monitors, scoreboard) inside a test like this.
class hello_test extends uvm_test;
  // Registers this class with the UVM "factory" so run_test("hello_test")
  // can create it by name.
  `uvm_component_utils(hello_test)

  function new(string name, uvm_component parent);
    super.new(name, parent);
  endfunction

  // run_phase is where simulation time passes.
  // raise/drop_objection tells UVM "don't end the sim until I'm done".
  task run_phase(uvm_phase phase);
    phase.raise_objection(this);
    `uvm_info("HELLO", "UVM is working in this simulator!", UVM_LOW)
    #10ns;
    phase.drop_objection(this);
  endtask
endclass

// A plain SystemVerilog module is still the top of the simulation.
// run_test() hands control over to UVM.
module tb_top;
  initial run_test("hello_test");
endmodule
