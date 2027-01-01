// uart_rx.sv
// UART receiver, 8N1 (1 start bit, 8 data bits LSB first, no parity, 1 stop bit).
//
// The line idles HIGH. A byte looks like this (one box = one bit time):
//
//   idle | start | d0 | d1 | d2 | d3 | d4 | d5 | d6 | d7 | stop | idle
//    1   |   0   |    data bits, least significant first  |  1   |  1
//
// How it works:
//   1. Two flip-flops synchronize the incoming line to our clock (the PC's
//      signal has nothing to do with our clock, so it can change at any time).
//   2. When the line falls, wait HALF a bit time and check it's still 0: that's
//      the middle of the start bit (a short glitch is ignored).
//   3. From there, sample every FULL bit time, so each sample lands in the middle
//      of a bit, as far as possible from the edges where the line changes.
//   4. The stop bit must be 1; otherwise flag a framing error.
//
// CLKS_PER_BIT = clock frequency / baud rate, e.g. 100 MHz / 115200 = 868.

`timescale 1ns/1ps

module uart_rx #(
    parameter int CLKS_PER_BIT = 868
) (
    input  logic       clk,
    input  logic       rst,
    input  logic       rx,          // serial line from the PC
    output logic [7:0] data,
    output logic       valid,       // 1-cycle pulse: data holds a new byte
    output logic       frame_err    // 1-cycle pulse: stop bit was 0
);

    // ---------------- synchronizer ----------------
    logic rx_meta, rx_s;
    always_ff @(posedge clk) begin
        if (rst) begin rx_meta <= 1'b1; rx_s <= 1'b1; end
        else     begin rx_meta <= rx;   rx_s <= rx_meta; end
    end

    // ---------------- receiver ----------------
    typedef enum logic [1:0] {IDLE, START, DATA, STOP} state_t;
    state_t state;
    logic [$clog2(CLKS_PER_BIT)-1:0] cnt;
    logic [2:0] bit_idx;
    logic [7:0] shreg;

    always_ff @(posedge clk) begin
        valid     <= 1'b0;
        frame_err <= 1'b0;
        if (rst) begin
            state <= IDLE; cnt <= '0; bit_idx <= '0; shreg <= '0; data <= '0;
        end else begin
            case (state)
                IDLE: if (!rx_s) begin                 // falling edge: maybe a start bit
                    state <= START;
                    cnt   <= '0;
                end
                START: if (cnt == CLKS_PER_BIT/2 - 1) begin
                    cnt <= '0;
                    if (!rx_s) begin state <= DATA; bit_idx <= '0; end   // still low: real start bit
                    else       state <= IDLE;                            // glitch: ignore
                end else cnt <= cnt + 1'b1;
                DATA: if (cnt == CLKS_PER_BIT - 1) begin
                    cnt <= '0;
                    shreg[bit_idx] <= rx_s;            // LSB first
                    if (bit_idx == 3'd7) state <= STOP;
                    else                 bit_idx <= bit_idx + 3'd1;
                end else cnt <= cnt + 1'b1;
                STOP: if (cnt == CLKS_PER_BIT - 1) begin
                    cnt   <= '0;
                    state <= IDLE;                     // we're mid-stop-bit: line is high
                    if (rx_s) begin data <= shreg; valid <= 1'b1; end
                    else            frame_err <= 1'b1;
                end else cnt <= cnt + 1'b1;
            endcase
        end
    end

endmodule
