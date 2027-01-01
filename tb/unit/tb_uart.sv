// tb_uart.sv
// Unit test for uart_rx and uart_tx.
//
//   Test 1  TB bit-bangs 256 bytes (every value) at the exact baud rate -> uart_rx
//   Test 2  same, but the "PC" clock is 3% fast and then 3% slow
//           (real UARTs never match perfectly; 8N1 tolerates roughly +/-4%)
//   Test 3  a bad stop bit -> frame_err, no valid
//   Test 4  a 1/4-bit glitch on an idle line -> ignored
//   Test 5  loopback: uart_tx -> uart_rx, 200 random bytes back to back

`timescale 1ns/1ps

module tb_uart;
    localparam int CPB = 16;                 // clocks per bit (small, so the sim is fast)

    logic clk = 0, rst = 1;
    always #5 clk = ~clk;

    // DUT 1: receiver driven by the testbench
    logic       line = 1'b1;
    logic [7:0] rx_data;
    logic       rx_valid, rx_ferr;
    uart_rx #(.CLKS_PER_BIT(CPB)) u_rx (.clk, .rst, .rx(line), .data(rx_data), .valid(rx_valid), .frame_err(rx_ferr));

    // DUT 2+3: transmitter looped back into a second receiver
    logic       tx_start = 0, tx_busy, tx_line;
    logic [7:0] tx_data = 0, lb_data;
    logic       lb_valid, lb_ferr;
    uart_tx #(.CLKS_PER_BIT(CPB)) u_tx  (.clk, .rst, .start(tx_start), .data(tx_data), .tx(tx_line), .busy(tx_busy));
    uart_rx #(.CLKS_PER_BIT(CPB)) u_rx2 (.clk, .rst, .rx(tx_line), .data(lb_data), .valid(lb_valid), .frame_err(lb_ferr));

    int errors = 0;

    // collect everything uart_rx outputs
    logic [7:0] got [$];
    int         ferrs = 0;
    always @(posedge clk) begin
        if (rx_valid) got.push_back(rx_data);
        if (rx_ferr)  ferrs++;
    end
    logic [7:0] lb_got [$];
    always @(posedge clk) if (lb_valid) lb_got.push_back(lb_data);

    // bit-bang one byte; bit_ns = length of one bit in ns
    task automatic send_byte(input logic [7:0] b, input real bit_ns, input bit good_stop = 1);
        line = 1'b0;                                  #(bit_ns);   // start
        for (int i = 0; i < 8; i++) begin line = b[i]; #(bit_ns); end
        line = good_stop;                             #(bit_ns);   // stop
        line = 1'b1;                                  #(bit_ns);   // idle gap
    endtask

    task automatic check_all(input string name, input int n_exp, input int first);
        if (got.size() != n_exp) begin
            errors++; $display("  %s: got %0d bytes, expected %0d", name, got.size(), n_exp);
        end
        for (int i = 0; i < got.size() && i < n_exp; i++)
            if (got[i] !== 8'(first + i)) begin
                errors++;
                if (errors < 5) $display("  %s: byte %0d = %h, expected %h", name, i, got[i], 8'(first + i));
            end
        $display("  %-28s %0d bytes, %0d errors so far", name, got.size(), errors);
        got.delete();
    endtask

    real bit_ns;
    initial begin
        bit_ns = CPB * 10.0;
        repeat (3) @(posedge clk); rst = 0; #100;

        $display("Test 1: every byte value at the exact baud rate");
        for (int b = 0; b < 256; b++) send_byte(b, bit_ns);
        #(bit_ns * 2); check_all("exact baud", 256, 0);

        $display("Test 2: sender 3%% fast, then 3%% slow");
        for (int b = 0; b < 256; b++) send_byte(b, bit_ns * 0.97);
        #(bit_ns * 2); check_all("3% fast", 256, 0);
        for (int b = 0; b < 256; b++) send_byte(b, bit_ns * 1.03);
        #(bit_ns * 2); check_all("3% slow", 256, 0);

        $display("Test 3: bad stop bit");
        send_byte(8'h5A, bit_ns, 0);
        #(bit_ns * 2);
        if (ferrs != 1 || got.size() != 0) begin
            errors++; $display("  frame error not flagged (ferrs=%0d, bytes=%0d)", ferrs, got.size());
        end else $display("  frame_err flagged, byte discarded: OK");
        got.delete();

        $display("Test 4: short glitch on the idle line");
        line = 0; #(bit_ns / 4); line = 1; #(bit_ns * 12);
        if (got.size() != 0) begin errors++; $display("  glitch was taken as a byte"); end
        else $display("  glitch ignored: OK");

        $display("Test 5: loopback uart_tx -> uart_rx, 200 random bytes");
        begin
            logic [7:0] sent [$];
            for (int i = 0; i < 200; i++) begin
                @(negedge clk);
                while (tx_busy) @(negedge clk);
                tx_data = $urandom_range(0, 255); tx_start = 1; sent.push_back(tx_data);
                @(negedge clk); tx_start = 0;
            end
            while (tx_busy) @(negedge clk);
            #(bit_ns * 2);
            if (lb_got.size() != 200) begin errors++; $display("  loopback got %0d bytes", lb_got.size()); end
            foreach (sent[i]) if (i < lb_got.size() && lb_got[i] !== sent[i]) begin
                errors++; if (errors < 5) $display("  loopback byte %0d: %h vs %h", i, lb_got[i], sent[i]);
            end
            $display("  %0d bytes looped back", lb_got.size());
        end

        if (errors == 0) $display("PASS: UART receiver and transmitter");
        else             $display("FAIL: %0d errors", errors);
        $finish;
    end
endmodule
