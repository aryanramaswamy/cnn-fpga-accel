// board_top.sv
// Top level for the Digilent Nexys A7-100T. Port names match the Digilent
// master XDC, so constraints/nexys_a7.xdc can use them directly.
//
//   PC --USB-UART--> uart_rx --> cnn_top --> result packet --> uart_tx --USB-UART--> PC
//                                   |
//                                   +--> 7-segment display (predicted digit) + LEDs
//
// Protocol (115200 baud, 8N1):
//   PC -> board : 784 bytes, the 28x28 image row by row (0 = black, 255 = white)
//   board -> PC : 42 bytes = 0xA5, class (0..9), then 10 scores as 4-byte
//                 little-endian signed integers
//
// Self-healing framing: if an image stops arriving part-way (e.g. the PC app
// was closed), the board resets the accelerator after TIMEOUT_CYCLES of silence
// (20 ms), so the next image starts cleanly at pixel 0.
//
// LEDs:  LED0 busy             LED1 a result has been produced
//        LED2 UART framing error (sticky)     LED3 byte dropped while busy (sticky)
//        LED4 timeout resync happened (sticky)
//        LED11..8 predicted class in binary   LED15 heartbeat (~1.5 Hz blink)
// Press CPU_RESET to reset everything and clear the sticky LEDs.

`timescale 1ns/1ps

module board_top #(
    parameter int CLKS_PER_BIT   = 868,          // 100 MHz / 115200 baud
    parameter int TIMEOUT_CYCLES = 2_000_000,    // 20 ms at 100 MHz
    parameter     WEIGHT_DIR     = ""            // "" = .mem files added to the Vivado project
) (
    input  logic        CLK100MHZ,
    input  logic        CPU_RESETN,              // button, active low
    input  logic        UART_TXD_IN,             // from the PC (PC transmits, we receive)
    output logic        UART_RXD_OUT,            // to the PC
    output logic [15:0] LED,
    output logic        CA, CB, CC, CD, CE, CF, CG, DP,
    output logic [7:0]  AN
);

    wire clk = CLK100MHZ;

    // =====================================================================
    // Reset: synchronize the button (2 flip-flops). The initial value 11
    // also gives a reset right after the FPGA is programmed.
    // =====================================================================
    logic [1:0] rst_sync = 2'b11;
    always_ff @(posedge clk) rst_sync <= {rst_sync[0], ~CPU_RESETN};
    wire btn_rst = rst_sync[1];

    // =====================================================================
    // UART receive -> pixel stream
    // =====================================================================
    logic [7:0] rx_data;
    logic       rx_valid, rx_ferr;
    uart_rx #(.CLKS_PER_BIT(CLKS_PER_BIT)) u_rx (
        .clk, .rst(btn_rst), .rx(UART_TXD_IN), .data(rx_data), .valid(rx_valid), .frame_err(rx_ferr));

    // =====================================================================
    // Timeout resync: count accepted bytes of the current image and the
    // cycles since the last byte; silence mid-image -> reset the accelerator.
    // =====================================================================
    logic        s_ready, busy, done, soft_rst;
    logic [9:0]  byte_cnt;
    logic [$clog2(TIMEOUT_CYCLES+1)-1:0] idle_cnt;

    always_ff @(posedge clk) begin
        if (btn_rst || soft_rst) begin
            byte_cnt <= '0;
            idle_cnt <= '0;
            soft_rst <= 1'b0;
        end else begin
            if (rx_valid && s_ready)
                byte_cnt <= (byte_cnt == 10'd783) ? 10'd0 : byte_cnt + 10'd1;
            if (rx_valid)                         idle_cnt <= '0;
            else if (idle_cnt != TIMEOUT_CYCLES)  idle_cnt <= idle_cnt + 1'b1;
            soft_rst <= (byte_cnt != 0) && (idle_cnt == TIMEOUT_CYCLES);
        end
    end

    // =====================================================================
    // The accelerator
    // =====================================================================
    logic [3:0]       class_o;
    logic [10*32-1:0] scores_o;
    logic [2:0]       dbg_step;

    cnn_top #(.WEIGHT_DIR(WEIGHT_DIR)) u_cnn (
        .clk, .rst(btn_rst || soft_rst),
        .s_valid(rx_valid), .s_ready, .s_data(rx_data),
        .busy, .done, .class_o, .scores_o, .dbg_step);

    // =====================================================================
    // Result packet -> UART transmit (42 bytes)
    // =====================================================================
    logic       tx_start, tx_busy;
    logic [7:0] tx_byte;
    logic [5:0] pkt_idx;                 // 0..41
    logic       sending;
    logic [3:0] pkt_class;
    logic [10*32-1:0] pkt_scores;

    uart_tx #(.CLKS_PER_BIT(CLKS_PER_BIT)) u_tx (
        .clk, .rst(btn_rst), .start(tx_start), .data(tx_byte), .tx(UART_RXD_OUT), .busy(tx_busy));

    always_comb begin
        if (pkt_idx == 6'd0)      tx_byte = 8'hA5;
        else if (pkt_idx == 6'd1) tx_byte = {4'd0, pkt_class};
        else                      tx_byte = pkt_scores[8*(pkt_idx - 6'd2) +: 8];   // little-endian
    end

    always_ff @(posedge clk) begin
        tx_start <= 1'b0;
        if (btn_rst) begin
            sending <= 1'b0; pkt_idx <= '0; pkt_class <= '0; pkt_scores <= '0;
        end else if (done) begin                       // new result: (re)start the packet
            pkt_class  <= class_o;
            pkt_scores <= scores_o;
            pkt_idx    <= '0;
            sending    <= 1'b1;
        end else if (sending && !tx_busy && !tx_start) begin
            tx_start <= 1'b1;                          // send byte pkt_idx
        end else if (sending && tx_start) begin
            if (pkt_idx == 6'd41) sending <= 1'b0;
            else                  pkt_idx <= pkt_idx + 6'd1;
        end
    end

    // =====================================================================
    // 7-segment display: predicted digit on the rightmost digit ('-' before
    // the first result), decimal point lit while busy. Segments and anodes
    // are ACTIVE LOW on the Nexys A7.
    // =====================================================================
    logic       have_result;
    logic [3:0] shown;
    always_ff @(posedge clk) begin
        if (btn_rst)   begin have_result <= 1'b0; shown <= '0; end
        else if (done) begin have_result <= 1'b1; shown <= class_o; end
    end

    logic [6:0] seg;                     // {g, f, e, d, c, b, a}, 1 = segment on
    always_comb begin
        if (!have_result) seg = 7'b1000000;           // '-'
        else case (shown)
            4'd0: seg = 7'b0111111;
            4'd1: seg = 7'b0000110;
            4'd2: seg = 7'b1011011;
            4'd3: seg = 7'b1001111;
            4'd4: seg = 7'b1100110;
            4'd5: seg = 7'b1101101;
            4'd6: seg = 7'b1111101;
            4'd7: seg = 7'b0000111;
            4'd8: seg = 7'b1111111;
            4'd9: seg = 7'b1101111;
            default: seg = 7'b1000000;
        endcase
    end
    assign {CG, CF, CE, CD, CC, CB, CA} = ~seg;
    assign DP = ~busy;
    assign AN = 8'b1111_1110;            // only digit 0 on

    // =====================================================================
    // LEDs
    // =====================================================================
    logic ferr_seen, drop_seen, resync_seen;
    logic [26:0] heartbeat = 27'd0;
    always_ff @(posedge clk) begin
        heartbeat <= heartbeat + 1'b1;
        if (btn_rst) begin
            ferr_seen <= 1'b0; drop_seen <= 1'b0; resync_seen <= 1'b0;
        end else begin
            if (rx_ferr)              ferr_seen   <= 1'b1;
            if (rx_valid && !s_ready) drop_seen   <= 1'b1;
            if (soft_rst)             resync_seen <= 1'b1;
        end
    end

    assign LED[0]     = busy;
    assign LED[1]     = have_result;
    assign LED[2]     = ferr_seen;
    assign LED[3]     = drop_seen;
    assign LED[4]     = resync_seen;
    assign LED[7:5]   = '0;
    assign LED[11:8]  = shown;
    assign LED[14:12] = '0;
    assign LED[15]    = heartbeat[26];

endmodule
