// tb_top.sv
// Top of the UVM simulation: clock, interface, DUT, and run_test().
// The test to run is picked on the command line: +UVM_TESTNAME=mnist_test

`timescale 1ns/1ps

module tb_top;
    import uvm_pkg::*;
    `include "uvm_macros.svh"
    import cnn_uvm_pkg::*;

    logic clk = 1'b0;
    always #5 clk = ~clk;                       // 100 MHz

    cnn_if vif (clk);

    cnn_top #(.WEIGHT_DIR("../../../mem/weights/")) dut (
        .clk      (clk),
        .rst      (vif.rst),
        .s_valid  (vif.s_valid),
        .s_ready  (vif.s_ready),
        .s_data   (vif.s_data),
        .busy     (vif.busy),
        .done     (vif.done),
        .class_o  (vif.class_o),
        .scores_o (vif.scores_o),
        .dbg_step (vif.dbg_step)
    );

    initial begin
        uvm_config_db #(virtual cnn_if)::set(null, "*", "vif", vif);
        run_test();
    end
endmodule
