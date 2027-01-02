// mac_lane.sv
// One MAC (multiply-accumulate) lane. The accelerator has P = 8 of these.
//
// Every cycle with en = 1:
//     acc <= (first ? bias : acc) + weight * act
//
//   weight : int8   (signed,   -128..127)
//   act    : uint8  (unsigned,    0..255)
//   bias   : int32, already scaled to the accumulator's scale (see design spec 4.1)
//   acc    : int32 running sum
//
// "first" marks the first input of a new output value: instead of adding to the
// old sum, we start from the bias. That saves a separate "load bias" cycle.

`timescale 1ns/1ps

// use_dsp: build the multiply-accumulate in a DSP48 block (what they're for)
// instead of ~90 LUTs per lane.
(* use_dsp = "yes" *)
module mac_lane (
    input  logic               clk,
    input  logic               rst,     // synchronous, active high
    input  logic               en,      // do one MAC this cycle
    input  logic               first,   // 1 = start a new sum from bias
    input  logic signed [7:0]  weight,
    input  logic        [7:0]  act,
    input  logic signed [31:0] bias,
    output logic signed [31:0] acc
);

    // act is UNSIGNED. Putting a 0 on top makes a 9-bit signed number that is
    // always positive, so the multiply below is a plain signed x signed.
    // int8 x 9-bit signed -> 17-bit signed product (fits: 127*255 = 32,385).
    logic signed [8:0]  act_s;
    logic signed [16:0] prod;

    assign act_s = $signed({1'b0, act});
    assign prod  = weight * act_s;

    // Every operand here is signed, so SystemVerilog sign-extends prod to
    // 32 bits before adding. (If ANY operand were unsigned, the whole
    // expression would become unsigned. That's a classic bug.)
    always_ff @(posedge clk) begin
        if (rst)
            acc <= '0;
        else if (en)
            acc <= (first ? bias : acc) + prod;
    end

endmodule
