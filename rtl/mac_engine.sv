// mac_engine.sv
// Runs ONE conv or fc layer on the P-lane MAC array (design spec 6.1 and 6.3).
//
//   conv: for each output position (y, x):
//           for each group g of P output channels:
//             for k = 0 .. K-1   (k walks c, ky, kx):
//               act  = SRC[c*Hin*Win + (y+ky)*Win + (x+kx)]   -> all P lanes
//               wgt  = WROM[W_BASE + g*K + k]                  -> 1 byte per lane
//             write lane p's result to DST[(g*P+p)*Hout*Wout + y*Wout + x]
//   fc  : same, with one "position" and act = SRC[k], result -> DST[g*P+p]
//   fc3 (cfg_requant = 0): no requantize, no writes; the raw int32 sums are
//         captured as scores_flat instead.
//
// PIPELINE (each stage is one clock cycle):
//   stage 0 "issue":  counters -> addresses for SRC RAM, weight ROM, bias ROM
//   stage 1 "data":   memories return data (1-cycle latency) -> lanes do a MAC
//   stage 2 "result": on the last k of a group, every lane's acc is final:
//                     requantize all P lanes and copy them to a holding bank
//   drain:            the holding bank is written to DST one value per cycle,
//                     WHILE the lanes already work on the next group.
// Signals named s1_* / s2_* are the stage-0 information delayed by 1 / 2 cycles,
// so it arrives together with the data it belongs to.
//
// Requirement: K > P + 2, so a group's drain finishes before the next capture.
// (Smallest K in LeNet-5 is 25; P is 8.)

`timescale 1ns/1ps

module mac_engine
    import cnn_params_pkg::*;
(
    input  logic        clk,
    input  logic        rst,
    // ---------------- control / layer configuration ----------------
    input  logic        start,         // 1-cycle pulse; cfg_* captured here
    input  logic        cfg_conv,      // 1 = conv layer, 0 = fc layer
    input  logic [5:0]  cfg_win,       // conv: input width  (28 or 12)
    input  logic [11:0] cfg_hwin,      // conv: input height * width (784 or 144)
    input  logic [5:0]  cfg_hout,      // conv: output height (24 or 8); fc: 1
    input  logic [5:0]  cfg_wout,      // conv: output width  (24 or 8); fc: 1
    input  logic [7:0]  cfg_nout,      // output channels / neurons (6,16,120,84,10)
    input  logic [8:0]  cfg_k,         // inputs per output (25,150,256,120,84)
    input  logic [4:0]  cfg_groups,    // ceil(nout / P)
    input  logic [$clog2(W_ROM_DEPTH)-1:0] cfg_wbase,
    input  logic [$clog2(B_ROM_DEPTH)-1:0] cfg_bbase,
    input  logic [4:0]  cfg_shift,     // requantize shift
    input  logic        cfg_requant,   // 1 = requantize + write DST, 0 = capture scores (fc3)
    output logic        busy,
    output logic        done,          // 1-cycle pulse after the last write
    // ---------------- memories ----------------
    output logic [11:0]                     src_raddr,   // feature-map RAM (read)
    input  logic [7:0]                      src_rdata,
    output logic [$clog2(W_ROM_DEPTH)-1:0]  w_addr,      // weight ROM
    input  logic [8*P-1:0]                  w_data,
    output logic [$clog2(B_ROM_DEPTH)-1:0]  b_addr,      // bias ROM
    input  logic [32*P-1:0]                 b_data,
    output logic                            dst_we,      // feature-map RAM (write)
    output logic [11:0]                     dst_waddr,
    output logic [7:0]                      dst_wdata,
    // ---------------- fc3 scores ----------------
    output logic [16*32-1:0]                scores_flat  // score i = bits [32*i +: 32], i < 10 used
);

    // =====================================================================
    // Configuration registers (held for the whole layer)
    // =====================================================================
    logic        CONV, REQ;
    logic [4:0]  GROUPS, SHIFT;
    logic [5:0]  WIN, HOUT, WOUT;
    logic [11:0] HWIN, HWOUT;
    logic [7:0]  NOUT;
    logic [8:0]  K;
    logic [$clog2(W_ROM_DEPTH)-1:0] WBASE;
    logic [$clog2(B_ROM_DEPTH)-1:0] BBASE;

    // =====================================================================
    // Stage 0: issue counters
    // =====================================================================
    logic        issuing;
    logic [5:0]  y, x;                 // output position (conv)
    logic [11:0] pos;                  // y*Wout + x, counted directly
    logic [4:0]  g;                    // group
    logic [8:0]  kk;                   // 0 .. K-1
    logic [4:0]  c;                    // conv: input channel   \ (k_last ends the loop,
    logic [2:0]  ky, kx;               // conv: kernel row/col   }  so no channel count needed)
                                       // k = c*25 + ky*5 + kx
    logic [$clog2(W_ROM_DEPTH)-1:0] w_grp;  // WBASE + g*K, updated per group

    wire k_last   = (kk == K - 9'd1);
    wire g_last   = (g == GROUPS - 5'd1);
    wire pos_last = (y == HOUT - 6'd1) && (x == WOUT - 6'd1);

    // Addresses (combinational from the counters; the memories register them)
    assign src_raddr = CONV ? (c * HWIN + (y + ky) * WIN + (x + kx)) : kk[7:0];
    assign w_addr    = w_grp + kk;
    assign b_addr    = BBASE + g;

    always_ff @(posedge clk) begin
        if (rst) begin
            issuing <= 1'b0;
            {y, x, pos, g, kk, c, ky, kx, w_grp} <= '0;
            {CONV, REQ, GROUPS, SHIFT, WIN, HOUT, WOUT, HWIN, HWOUT, NOUT, K, WBASE, BBASE} <= '0;
        end else if (start && !busy) begin
            CONV <= cfg_conv;   REQ <= cfg_requant;  GROUPS <= cfg_groups;
            SHIFT <= cfg_shift; WIN <= cfg_win;      HOUT <= cfg_hout; WOUT <= cfg_wout;
            HWIN <= cfg_hwin;   HWOUT <= cfg_hout * cfg_wout;
            NOUT <= cfg_nout;   K <= cfg_k;          WBASE <= cfg_wbase; BBASE <= cfg_bbase;
            {y, x, pos, g, kk, c, ky, kx} <= '0;
            w_grp   <= cfg_wbase;
            issuing <= 1'b1;
        end else if (issuing) begin
            if (!k_last) begin
                // ---- next input of the same group ----
                kk <= kk + 9'd1;
                if (kx == 3'd4) begin
                    kx <= '0;
                    if (ky == 3'd4) begin ky <= '0; c <= c + 5'd1; end
                    else ky <= ky + 3'd1;
                end else
                    kx <= kx + 3'd1;
            end else begin
                // ---- group finished ----
                {kk, c, ky, kx} <= '0;
                if (!g_last) begin
                    g     <= g + 5'd1;
                    w_grp <= w_grp + K;
                end else begin
                    g     <= '0;
                    w_grp <= WBASE;
                    if (pos_last)
                        issuing <= 1'b0;                 // that was the very last input
                    else begin
                        pos <= pos + 12'd1;
                        if (x == WOUT - 6'd1) begin x <= '0; y <= y + 6'd1; end
                        else x <= x + 6'd1;
                    end
                end
            end
        end
    end

    // =====================================================================
    // Stage 1: data arrives -> the P lanes do one MAC each
    // =====================================================================
    logic        s1_valid, s1_first, s1_last;
    logic [4:0]  s1_g;
    logic [11:0] s1_pos;

    always_ff @(posedge clk) begin
        if (rst) begin
            s1_valid <= 1'b0; s1_first <= 1'b0; s1_last <= 1'b0; s1_g <= '0; s1_pos <= '0;
        end else begin
            s1_valid <= issuing;
            s1_first <= issuing && (kk == 9'd0);
            s1_last  <= issuing && k_last;
            s1_g     <= g;
            s1_pos   <= pos;
        end
    end

    logic signed [31:0] acc [P];
    logic        [7:0]  rq  [P];

    for (genvar p = 0; p < P; p++) begin : g_lane
        mac_lane u_lane (
            .clk, .rst,
            .en    (s1_valid),
            .first (s1_first),
            .weight(w_data[8*p +: 8]),
            .act   (src_rdata),
            .bias  (b_data[32*p +: 32]),
            .acc   (acc[p])
        );
        requant u_rq (.acc(acc[p]), .shift(SHIFT), .out(rq[p]));
    end

    // =====================================================================
    // Stage 2: the group's sums are final -> capture into the holding bank
    // =====================================================================
    logic        s2_valid, s2_last;
    logic [4:0]  s2_g;
    logic [11:0] s2_pos;

    always_ff @(posedge clk) begin
        if (rst) begin
            s2_valid <= 1'b0; s2_last <= 1'b0; s2_g <= '0; s2_pos <= '0;
        end else begin
            s2_valid <= s1_valid;
            s2_last  <= s1_valid && s1_last;
            s2_g     <= s1_g;
            s2_pos   <= s1_pos;
        end
    end

    // first output index of the group (g*P) and how many lanes are real
    logic [7:0] s2_o0, s2_nvalid;
    always_comb begin
        s2_o0     = s2_g * P;
        s2_nvalid = (NOUT - s2_o0 >= P) ? P : (NOUT - s2_o0);
    end

    logic [7:0]  hold  [P];        // requantized results waiting to be written
    logic [7:0]  hold_o0, hold_n;
    logic [11:0] hold_pos;
    logic        draining;
    logic [3:0]  dp;               // which lane is being written now
    logic signed [31:0] scores [16];

    always_ff @(posedge clk) begin
        if (rst) begin
            draining <= 1'b0; dp <= '0; hold_o0 <= '0; hold_n <= '0; hold_pos <= '0;
            for (int i = 0; i < 16; i++) scores[i] <= '0;
            for (int p = 0; p < P; p++) hold[p] <= '0;
        end else begin
            // ---- drain: one write per cycle ----
            if (draining) begin
                if (dp == hold_n - 1) draining <= 1'b0;
                else                  dp <= dp + 4'd1;
            end
            // ---- capture (always lands after the previous drain finished) ----
            if (s2_last) begin
                if (REQ) begin
                    for (int p = 0; p < P; p++) hold[p] <= rq[p];
                    hold_o0  <= s2_o0;
                    hold_n   <= s2_nvalid;
                    hold_pos <= s2_pos;
                    draining <= 1'b1;
                    dp       <= '0;
                end else begin
                    for (int p = 0; p < P; p++)
                        if (s2_o0 + p < 16) scores[s2_o0 + p] <= acc[p];
                end
            end
        end
    end

    assign dst_we    = draining;
    assign dst_wdata = hold[dp[2:0]];
    assign dst_waddr = (hold_o0 + dp) * HWOUT + hold_pos;

    for (genvar i = 0; i < 16; i++) begin : g_scores
        assign scores_flat[32*i +: 32] = scores[i];
    end

    // =====================================================================
    // busy / done
    // =====================================================================
    assign busy = issuing || s1_valid || s2_valid || draining;

    logic busy_q;
    always_ff @(posedge clk) begin
        if (rst) begin busy_q <= 1'b0; done <= 1'b0; end
        else begin
            busy_q <= busy;
            done   <= busy_q && !busy;      // 1-cycle pulse when busy falls
        end
    end

    // =====================================================================
    // Simulation-only check of the timing requirement
    // =====================================================================
    // synthesis translate_off
    always @(posedge clk)
        if (s2_last && REQ && draining && !(dp == hold_n - 1))
            $error("mac_engine: capture while still draining (K must be > P + 2)");
    // synthesis translate_on

endmodule
