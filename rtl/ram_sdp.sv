// ram_sdp.sv
// Simple dual-port RAM: one WRITE port and one READ port that work at the
// same time, both on the same clock. Used for feature-map buffers A and B.
//
//   write: if we = 1 on a rising edge, mem[waddr] <= wdata
//   read : 1 cycle latency, rdata = mem[raddr] from the cycle before
//
// If you read and write the SAME address in the same cycle, you get the OLD
// value ("read-first"). Our design never does that, because each layer reads
// one buffer and writes the other (ping-pong).
//
// 4096 x 8 bits = 32 Kbit, which fits in one BRAM36.

`timescale 1ns/1ps

module ram_sdp #(
    parameter int WIDTH = 8,
    parameter int DEPTH = 4096
) (
    input  logic                     clk,
    // write port
    input  logic                     we,
    input  logic [$clog2(DEPTH)-1:0] waddr,
    input  logic [WIDTH-1:0]         wdata,
    // read port
    input  logic [$clog2(DEPTH)-1:0] raddr,
    output logic [WIDTH-1:0]         rdata
);

    (* ram_style = "block" *) logic [WIDTH-1:0] mem [0:DEPTH-1];

    always_ff @(posedge clk) begin
        if (we)
            mem[waddr] <= wdata;
        rdata <= mem[raddr];
    end

endmodule
