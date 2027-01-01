// tb_board.sv
// System test of board_top: the testbench plays the PC on the other end of the
// USB-UART cable. It sends images as real serial bits and decodes the 42-byte
// reply, so this checks uart_rx -> cnn_top -> packet -> uart_tx -> 7-seg + LEDs.
//
// The baud rate is scaled up (16 clocks per bit instead of 868) and the resync
// timeout scaled down, so the simulation runs in seconds. The logic is the same.
//
//   Test 1  5 images: reply packet (header, class, 10 scores) vs golden model,
//           7-segment digit and LED[11:8] show the class
//   Test 2  image stops after 300 bytes -> timeout resync (LED4), then the
//           full image is sent again and must be classified correctly
//   Test 3  extra bytes sent while busy -> dropped (LED3); the next image still works

`timescale 1ns/1ps

module tb_board;
    localparam int CPB     = 16;
    localparam int TIMEOUT = 3000;
    localparam real BIT_NS = CPB * 10.0;
    localparam string VDIR = "../../../mem/vectors/";

    logic        clk = 0, resetn = 0, pc_tx = 1'b1;
    logic        pc_rx;
    logic [15:0] LED;
    logic        CA, CB, CC, CD, CE, CF, CG, DP;
    logic [7:0]  AN;
    always #5 clk = ~clk;

    board_top #(.CLKS_PER_BIT(CPB), .TIMEOUT_CYCLES(TIMEOUT), .WEIGHT_DIR("../../../mem/weights/")) dut (
        .CLK100MHZ(clk), .CPU_RESETN(resetn), .UART_TXD_IN(pc_tx), .UART_RXD_OUT(pc_rx),
        .LED, .CA, .CB, .CC, .CD, .CE, .CF, .CG, .DP, .AN);

    logic [7:0]  imgs   [0:5*784-1];
    logic [31:0] escore [0:5*10-1];
    logic [3:0]  eclass [0:4];
    int errors = 0;

    // ---------------- the "PC": send bytes ----------------
    task automatic send_byte(input logic [7:0] b);
        pc_tx = 1'b0;                                  #(BIT_NS);
        for (int i = 0; i < 8; i++) begin pc_tx = b[i]; #(BIT_NS); end
        pc_tx = 1'b1;                                  #(BIT_NS * 2);   // stop + small gap
    endtask

    task automatic send_image(input int i, input int n_bytes = 784);
        for (int p = 0; p < n_bytes; p++) send_byte(imgs[i*784 + p]);
    endtask

    // ---------------- the "PC": receive bytes ----------------
    logic [7:0] rxq [$];
    initial forever begin
        logic [7:0] b;
        @(negedge pc_rx);                              // start bit begins
        #(BIT_NS * 1.5);                               // middle of data bit 0
        for (int i = 0; i < 8; i++) begin b[i] = pc_rx; #(BIT_NS); end
        rxq.push_back(b);                              // now in the middle of the stop bit
    end

    function automatic int seg_digit();
        case (~{CG, CF, CE, CD, CC, CB, CA})
            7'b0111111: return 0;  7'b0000110: return 1;  7'b1011011: return 2;
            7'b1001111: return 3;  7'b1100110: return 4;  7'b1101101: return 5;
            7'b1111101: return 6;  7'b0000111: return 7;  7'b1111111: return 8;
            7'b1101111: return 9;  7'b1000000: return -1;              // '-'
            default:    return -2;
        endcase
    endfunction

    // wait for the 42-byte reply and check it against image i
    task automatic check_reply(input int i, input string name);
        int t = 0, cls, err0 = errors;
        logic signed [31:0] sc;
        while (rxq.size() < 42) begin
            #1000; t++;
            if (t > 5000) begin
                $display("  %s: TIMEOUT waiting for reply (%0d bytes)", name, rxq.size());
                $display("FAIL"); $finish;
            end
        end
        if (rxq[0] !== 8'hA5) begin errors++; $display("  %s: bad header %h", name, rxq[0]); end
        cls = rxq[1];
        if (cls != eclass[i]) begin errors++; $display("  %s: class %0d, expected %0d", name, cls, eclass[i]); end
        for (int c = 0; c < 10; c++) begin
            sc = {rxq[2+4*c+3], rxq[2+4*c+2], rxq[2+4*c+1], rxq[2+4*c]};
            if (sc !== escore[i*10 + c]) begin
                errors++; $display("  %s: score[%0d] %0d, expected %0d", name, c, sc, $signed(escore[i*10 + c]));
            end
        end
        #(BIT_NS * 4);
        if (seg_digit() != eclass[i]) begin errors++; $display("  %s: 7-seg shows %0d", name, seg_digit()); end
        if (LED[11:8] != eclass[i])   begin errors++; $display("  %s: LED[11:8] = %0d", name, LED[11:8]); end
        $display("  %-26s class %0d (7-seg %0d), %0d errors", name, cls, seg_digit(), errors - err0);
        rxq.delete();
    endtask

    initial begin
        $readmemh({VDIR, "images.mem"},          imgs,   0, 5*784 - 1);
        $readmemh({VDIR, "expected_scores.mem"}, escore, 0, 5*10 - 1);
        $readmemh({VDIR, "expected_class.mem"},  eclass, 0, 4);

        #200 resetn = 1;                                   // release the reset button
        #500;
        if (seg_digit() != -1) begin errors++; $display("7-seg should show '-' before the first result"); end

        $display("Test 1: 5 images over the serial line");
        for (int i = 0; i < 5; i++) begin
            send_image(i);
            check_reply(i, $sformatf("image %0d", i));
        end

        $display("Test 2: image cut off after 300 bytes -> timeout resync");
        send_image(3, 300);
        #(TIMEOUT * 10 * 2);
        if (!LED[4]) begin errors++; $display("  LED4 (resync) not set"); end
        else $display("  resync happened (LED4 on)");
        send_image(3);
        check_reply(3, "image 3 after resync");

        $display("Test 3: bytes sent while busy are dropped");
        send_image(4);
        for (int k = 0; k < 3; k++) send_byte(8'h55);      // the accelerator is computing now
        check_reply(4, "image 4 (extra bytes)");
        if (!LED[3]) begin errors++; $display("  LED3 (dropped byte) not set"); end
        else $display("  dropped bytes flagged (LED3 on)");
        send_image(0);
        check_reply(0, "image 0 afterwards");

        if (errors == 0) $display("PASS: board_top works end to end over UART");
        else             $display("FAIL: %0d errors", errors);
        $finish;
    end
endmodule
