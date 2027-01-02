// pool2x2.sv
// 2x2 max-pool pass: reads a C x H x W feature map from one buffer and writes
// the C x H/2 x W/2 result into the other buffer.
//
// For each output value it reads the 4 inputs of its 2x2 block, one per cycle,
// keeps the biggest, and writes it. So it takes about 4 cycles per output.
//
// Memory layout (design spec 5.3): addr = c*H*W + row*W + col
//
// The source RAM has 1 cycle of read latency, so the block is a tiny pipeline:
//   cycle t   : put a read address out (stage "issue")
//   cycle t+1 : that read's data arrives on rdata (stage "data")
// Signals with a _d suffix are "delayed" copies that travel with the read,
// so when the data arrives we still know which of the 4 reads it was.
//
// Usage: set cfg_*, pulse start for 1 cycle. busy goes high; done pulses for
// 1 cycle after the last write.

`timescale 1ns/1ps

module pool2x2 (
    input  logic        clk,
    input  logic        rst,        // synchronous, active high
    // control
    input  logic        start,      // 1-cycle pulse; cfg_* are captured here
    input  logic [4:0]  cfg_c,      // channels          (6 for pool1, 16 for pool2)
    input  logic [5:0]  cfg_h,      // input height      (24 / 8), must be even
    input  logic [5:0]  cfg_w,      // input width       (24 / 8), must be even
    output logic        busy,
    output logic        done,       // 1-cycle pulse when finished
    // read port of the SOURCE buffer
    output logic [11:0] raddr,
    input  logic [7:0]  rdata,
    // write port of the DESTINATION buffer
    output logic        we,
    output logic [11:0] waddr,
    output logic [7:0]  wdata
);

    // ---------------- configuration (held for the whole pass) ----------------
    logic [4:0]  C;
    logic [5:0]  H, W, HO, WO;     // HO, WO = output height / width

    // ---------------- issue-stage counters ----------------
    // (c, y, x) = which OUTPUT value we're working on; ph = which of its 4 inputs
    logic [4:0]  c;
    logic [5:0]  y, x;
    logic [1:0]  ph;               // 0 = top-left, 1 = top-right, 2 = bottom-left, 3 = bottom-right
    logic [11:0] oidx;             // output index = c*HO*WO + y*WO + x (just counts up)
    logic        issuing;          // 1 while we still have reads to send

    // ---------------- data-stage (delayed) signals ----------------
    logic        v_d;              // a read was issued last cycle, so rdata is valid now
    logic [1:0]  ph_d;
    logic [11:0] oidx_d;
    logic [7:0]  maxv;             // running max of this block's reads so far
    logic        last_d;           // the read arriving now is the very last one

    // Read address for (c, 2y + dy, 2x + dx) with dy = ph[1], dx = ph[0].
    // blk = address of the block's top-left pixel, kept up to date by ADDING
    // (no multipliers, which were slow): the 4 reads are blk, blk+1, blk+W, blk+W+1.
    // Next block: +2; at the end of a row: +W+2 (skips the odd row). That same
    // +W+2 also lands on the next channel, because channels are stored back to back.
    logic [11:0] blk;
    assign raddr = blk + (ph[1] ? {6'd0, W} : 12'd0) + {11'd0, ph[0]};

    wire last_read = (c == C - 1) && (y == HO - 1) && (x == WO - 1) && (ph == 2'd3);

    // ---------------- issue stage ----------------
    always_ff @(posedge clk) begin
        if (rst) begin
            issuing <= 1'b0;
            c <= '0; y <= '0; x <= '0; ph <= '0; oidx <= '0; blk <= '0;
            C <= '0; H <= '0; W <= '0; HO <= '0; WO <= '0;
        end else if (start && !busy) begin
            C     <= cfg_c;
            H     <= cfg_h;
            W     <= cfg_w;
            HO    <= cfg_h >> 1;
            WO    <= cfg_w >> 1;
            c <= '0; y <= '0; x <= '0; ph <= '0; oidx <= '0; blk <= '0;
            issuing <= 1'b1;
        end else if (issuing) begin
            ph <= ph + 2'd1;                          // next of the 4 reads
            if (ph == 2'd3) begin                     // block finished -> next output
                oidx <= oidx + 12'd1;
                blk  <= (x == WO - 1) ? blk + {6'd0, W} + 12'd2 : blk + 12'd2;
                if (x == WO - 1) begin
                    x <= '0;
                    if (y == HO - 1) begin
                        y <= '0;
                        c <= c + 5'd1;
                    end else
                        y <= y + 6'd1;
                end else
                    x <= x + 6'd1;
            end
            if (last_read)
                issuing <= 1'b0;                      // all reads sent
        end
    end

    // ---------------- data stage ----------------
    always_ff @(posedge clk) begin
        if (rst) begin
            v_d <= 1'b0; ph_d <= '0; oidx_d <= '0; last_d <= 1'b0; maxv <= '0;
        end else begin
            v_d    <= issuing;                        // the read sent this cycle arrives next cycle
            ph_d   <= ph;
            oidx_d <= oidx;
            last_d <= issuing && last_read;
            if (v_d)
                maxv <= (ph_d == 2'd0) ? rdata                     // first of 4: start fresh
                                       : ((rdata > maxv) ? rdata : maxv);
        end
    end

    // On the 4th read of a block, write max(previous 3, this one) right away.
    assign we    = v_d && (ph_d == 2'd3);
    assign waddr = oidx_d;
    assign wdata = (rdata > maxv) ? rdata : maxv;

    // ---------------- status ----------------
    assign busy = issuing || v_d;

    always_ff @(posedge clk) begin
        if (rst) done <= 1'b0;
        else     done <= v_d && last_d;               // pulse right after the last write
    end

endmodule
