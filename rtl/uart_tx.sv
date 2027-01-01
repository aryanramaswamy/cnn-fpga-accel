// uart_tx.sv
// UART transmitter, 8N1. Pulse `start` with a byte on `data` while busy = 0;
// the byte goes out as start bit (0), 8 data bits LSB first, stop bit (1).

`timescale 1ns/1ps

module uart_tx #(
    parameter int CLKS_PER_BIT = 868
) (
    input  logic       clk,
    input  logic       rst,
    input  logic       start,       // 1-cycle pulse, only when busy = 0
    input  logic [7:0] data,
    output logic       tx,          // serial line to the PC (idles high)
    output logic       busy
);

    logic [9:0] frame;              // {stop, d7..d0, start}, shifted out LSB first
    logic [3:0] nbits;              // bits still to send
    logic [$clog2(CLKS_PER_BIT)-1:0] cnt;

    assign busy = (nbits != 0);

    always_ff @(posedge clk) begin
        if (rst) begin
            tx <= 1'b1; frame <= '1; nbits <= '0; cnt <= '0;
        end else if (!busy) begin
            tx <= 1'b1;
            if (start) begin
                frame <= {1'b1, data, 1'b0};
                nbits <= 4'd10;
                cnt   <= '0;
                tx    <= 1'b0;                          // start bit goes out right away
            end
        end else if (cnt == CLKS_PER_BIT - 1) begin
            cnt   <= '0;
            frame <= {1'b1, frame[9:1]};                // next bit
            nbits <= nbits - 4'd1;
            tx    <= (nbits == 4'd1) ? 1'b1 : frame[1];
        end else
            cnt <= cnt + 1'b1;
    end

endmodule
