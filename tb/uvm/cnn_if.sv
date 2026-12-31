// cnn_if.sv
// The interface bundles every cnn_top port into one object the UVM classes
// can hold a handle to ("virtual interface").
//
// CLOCKING BLOCKS make the timing rules automatic:
//   * inputs  are sampled 1 step BEFORE the rising edge (#1step), exactly the
//     values the DUT uses at that edge  -> the handshake rule from Phase 4
//   * outputs are driven 1 ns AFTER the rising edge (#1), so they're stable
//     long before the next edge
// The driver uses drv_cb, the monitors use mon_cb.
//
// ASSERTIONS (SVA) check the interface rules from design spec section 7 on
// every clock edge, for the whole simulation, no matter which test runs.
// Failures are reported with `uvm_error, so they count in the UVM report
// summary (UVM_ERROR) and make the test fail. A plain $error would not.

`timescale 1ns/1ps

interface cnn_if (input logic clk);
    import uvm_pkg::*;
    `include "uvm_macros.svh"

    logic             rst     = 1'b1;   // start in reset until the driver releases it
    logic             s_valid = 1'b0;
    logic             s_ready;
    logic [7:0]       s_data  = '0;
    logic             busy;
    logic             done;
    logic [3:0]       class_o;
    logic [10*32-1:0] scores_o;
    logic [2:0]       dbg_step;

    clocking drv_cb @(posedge clk);
        default input #1step output #1;
        output rst, s_valid, s_data;
        input  s_ready, busy, dbg_step;      // dbg_step: so the driver can aim a reset at a layer
    endclocking

    clocking mon_cb @(posedge clk);
        default input #1step;
        input rst, s_valid, s_ready, s_data, busy, done, class_o, scores_o, dbg_step;
    endclocking

    // ---------------- assertions (spec section 7) ----------------
    // A1: never ready while busy, always ready while idle
    a_ready_busy: assert property (@(posedge clk) disable iff (rst) busy |-> !s_ready)
        else `uvm_error("SVA", "SVA: s_ready high while busy")
    a_ready_idle: assert property (@(posedge clk) disable iff (rst) !busy |-> s_ready)
        else `uvm_error("SVA", "SVA: s_ready low while idle")
    // A2: done is a single-cycle pulse
    a_done_pulse: assert property (@(posedge clk) disable iff (rst) done |=> !done)
        else `uvm_error("SVA", "SVA: done high for more than one cycle")
    // A3: the result only changes together with done, or because of a reset
    //     (reset clears it; with a 1-cycle reset that change is first visible
    //     on the edge right after rst falls, hence !$past(rst))
    a_result_stable: assert property (@(posedge clk) disable iff (rst)
                                      (!done && !$past(rst)) |-> ($stable(class_o) && $stable(scores_o)))
        else `uvm_error("SVA", "SVA: class_o/scores_o changed without done")
    // A4: the predicted class is always a digit
    a_class_range: assert property (@(posedge clk) disable iff (rst) class_o <= 4'd9)
        else `uvm_error("SVA", "SVA: class_o out of range")
    // A5: no unknown (X/Z) values on the outputs once out of reset
    a_no_x: assert property (@(posedge clk) disable iff (rst)
                             !$isunknown({s_ready, busy, done, class_o, dbg_step}))
        else `uvm_error("SVA", "SVA: X or Z on an output")
    // A6: dbg_step never goes past 6
    a_step_range: assert property (@(posedge clk) disable iff (rst) dbg_step <= 3'd6)
        else `uvm_error("SVA", "SVA: dbg_step out of range")
endinterface
