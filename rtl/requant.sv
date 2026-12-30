// requant.sv
// Turns a 32-bit accumulator back into an 8-bit activation (design spec 4.3):
//
//     r   = (acc + 2^(shift-1)) >>> shift     round half up, ARITHMETIC shift
//     out = clamp(r, 0, 255)                  saturation, and also the ReLU
//
// Purely combinational (no clock). shift must be 1..31.

`timescale 1ns/1ps

module requant (
    input  logic signed [31:0] acc,
    input  logic        [4:0]  shift,
    output logic        [7:0]  out
);

    // 33 bits so that adding the rounding constant can never overflow,
    // even when acc is close to the int32 maximum.
    logic signed [32:0] half;
    logic signed [32:0] sum;
    logic signed [32:0] r;

    assign half = 33'sd1 <<< (shift - 5'd1);   // 2^(shift-1)
    assign sum  = acc + half;                  // acc is sign-extended to 33 bits
    assign r    = sum >>> shift;               // >>> keeps the sign (arithmetic)

    assign out  = (r < 0)   ? 8'd0   :         // negative -> 0   (ReLU)
                  (r > 255) ? 8'd255 :         // too big  -> 255 (saturate)
                              r[7:0];

endmodule
