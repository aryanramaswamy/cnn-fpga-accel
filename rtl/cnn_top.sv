// cnn_top.sv
// The complete LeNet-5 accelerator (design spec section 7).
//
//   1. LOAD   : accept 784 pixels on the valid/ready stream into buffer A
//   2. RUN    : the controller walks the 7-step layer table (spec 6.2),
//               starting mac_engine or pool2x2 for each step and waiting for done
//                 step 0 conv1  A -> B      step 4 fc1  A -> B
//                 step 1 pool1  B -> A      step 5 fc2  B -> A
//                 step 2 conv2  A -> B      step 6 fc3  A -> scores
//                 step 3 pool2  B -> A
//   3. ARGMAX : scan the 10 int32 scores, one per cycle (ties: lower index wins)
//   4. DONE   : register class_o / scores_o, pulse done, go back to LOAD
//
// Ping-pong buffers: only ONE unit (engine or pool) is active at a time, so
// the muxes below just route that unit to the right buffer for the current step.

`timescale 1ns/1ps

module cnn_top
    import cnn_params_pkg::*;
#(
    parameter WEIGHT_DIR = ""        // folder holding the .mem files ("" = Vivado project files)
) (
    input  logic             clk,
    input  logic             rst,        // synchronous, active high
    // pixel stream (valid/ready): 784 pixels, row by row
    input  logic             s_valid,
    output logic             s_ready,
    input  logic [7:0]       s_data,
    // status / result
    output logic             busy,
    output logic             done,       // 1-cycle pulse
    output logic [3:0]       class_o,    // held until the next done
    output logic [10*32-1:0] scores_o,   // score i = bits [32*i +: 32], signed, held
    output logic [2:0]       dbg_step
);

    // =====================================================================
    // Controller state
    // =====================================================================
    typedef enum logic [2:0] {S_LOAD, S_START, S_WAIT, S_ARGMAX, S_DONE} state_t;
    state_t      state;
    logic [2:0]  step;
    logic [9:0]  pix_cnt;

    wire step_is_pool = (step == 3'd1) || (step == 3'd3);
    wire src_is_a     = (step == 3'd0) || (step == 3'd2) || (step == 3'd4) || (step == 3'd6);
    wire dst_is_a     = (step == 3'd1) || (step == 3'd3) || (step == 3'd5);
    wire running      = (state == S_START) || (state == S_WAIT);
    wire pix_accept   = (state == S_LOAD) && s_valid;      // s_ready is 1 in LOAD

    // =====================================================================
    // Memories
    // =====================================================================
    logic        a_we, b_we;
    logic [11:0] a_waddr, a_raddr, b_waddr, b_raddr;
    logic [7:0]  a_wdata, a_rdata, b_wdata, b_rdata;

    ram_sdp u_buf_a (.clk, .we(a_we), .waddr(a_waddr), .wdata(a_wdata), .raddr(a_raddr), .rdata(a_rdata));
    ram_sdp u_buf_b (.clk, .we(b_we), .waddr(b_waddr), .wdata(b_wdata), .raddr(b_raddr), .rdata(b_rdata));

    logic [$clog2(W_ROM_DEPTH)-1:0] w_addr;
    logic [8*P-1:0]                 w_data;
    logic [$clog2(B_ROM_DEPTH)-1:0] b_addr;
    logic [32*P-1:0]                b_data;

    rom_sync #(.WIDTH(8*P),  .DEPTH(W_ROM_DEPTH), .INIT_FILE({WEIGHT_DIR, W_ROM_FILE}))
        u_wrom (.clk, .addr(w_addr), .data(w_data));
    rom_sync #(.WIDTH(32*P), .DEPTH(B_ROM_DEPTH), .INIT_FILE({WEIGHT_DIR, B_ROM_FILE}))
        u_brom (.clk, .addr(b_addr), .data(b_data));

    // =====================================================================
    // Compute units
    // =====================================================================
    logic        unit_start;                       // 1-cycle pulse in S_START
    wire         eng_start  = unit_start && !step_is_pool;
    wire         pool_start = unit_start &&  step_is_pool;

    // ---- engine configuration for the current step (LeNet-5 shapes) ----
    logic        cfg_conv, cfg_req;
    logic [5:0]  cfg_win, cfg_hout, cfg_wout;
    logic [11:0] cfg_hwin;
    logic [7:0]  cfg_nout;
    logic [8:0]  cfg_k;
    logic [4:0]  cfg_groups, cfg_shift;
    logic [$clog2(W_ROM_DEPTH)-1:0] cfg_wbase;
    logic [$clog2(B_ROM_DEPTH)-1:0] cfg_bbase;

    always_comb begin
        // defaults = an fc layer
        cfg_conv = 1'b0; cfg_req = 1'b1;
        cfg_win = 6'd1; cfg_hwin = 12'd1; cfg_hout = 6'd1; cfg_wout = 6'd1;
        cfg_nout = '0; cfg_k = '0; cfg_groups = '0; cfg_shift = 5'd1;
        cfg_wbase = '0; cfg_bbase = '0;
        case (step)
            3'd0: begin  // conv1: 1x28x28 -> 6x24x24
                cfg_conv = 1'b1; cfg_win = 6'd28; cfg_hwin = 12'd784; cfg_hout = 6'd24; cfg_wout = 6'd24;
                cfg_nout = CONV1_N_OUT; cfg_k = CONV1_K; cfg_groups = CONV1_GROUPS;
                cfg_wbase = CONV1_W_BASE; cfg_bbase = CONV1_B_BASE; cfg_shift = CONV1_SHIFT;
            end
            3'd2: begin  // conv2: 6x12x12 -> 16x8x8
                cfg_conv = 1'b1; cfg_win = 6'd12; cfg_hwin = 12'd144; cfg_hout = 6'd8; cfg_wout = 6'd8;
                cfg_nout = CONV2_N_OUT; cfg_k = CONV2_K; cfg_groups = CONV2_GROUPS;
                cfg_wbase = CONV2_W_BASE; cfg_bbase = CONV2_B_BASE; cfg_shift = CONV2_SHIFT;
            end
            3'd4: begin  // fc1: 256 -> 120
                cfg_nout = FC1_N_OUT; cfg_k = FC1_K; cfg_groups = FC1_GROUPS;
                cfg_wbase = FC1_W_BASE; cfg_bbase = FC1_B_BASE; cfg_shift = FC1_SHIFT;
            end
            3'd5: begin  // fc2: 120 -> 84
                cfg_nout = FC2_N_OUT; cfg_k = FC2_K; cfg_groups = FC2_GROUPS;
                cfg_wbase = FC2_W_BASE; cfg_bbase = FC2_B_BASE; cfg_shift = FC2_SHIFT;
            end
            3'd6: begin  // fc3: 84 -> 10 raw scores
                cfg_req = 1'b0;
                cfg_nout = FC3_N_OUT; cfg_k = FC3_K; cfg_groups = FC3_GROUPS;
                cfg_wbase = FC3_W_BASE; cfg_bbase = FC3_B_BASE;
            end
            default: ;
        endcase
    end

    logic        eng_busy, eng_done, eng_we;
    logic [11:0] eng_raddr, eng_waddr;
    logic [7:0]  eng_rdata, eng_wdata;
    logic [16*32-1:0] eng_scores;

    mac_engine u_engine (
        .clk, .rst, .start(eng_start),
        .cfg_conv, .cfg_win, .cfg_hwin, .cfg_hout, .cfg_wout, .cfg_nout, .cfg_k,
        .cfg_groups, .cfg_wbase, .cfg_bbase, .cfg_shift, .cfg_requant(cfg_req),
        .busy(eng_busy), .done(eng_done),
        .src_raddr(eng_raddr), .src_rdata(eng_rdata),
        .w_addr, .w_data, .b_addr, .b_data,
        .dst_we(eng_we), .dst_waddr(eng_waddr), .dst_wdata(eng_wdata),
        .scores_flat(eng_scores)
    );

    logic        pool_busy, pool_done, pool_we;
    logic [11:0] pool_raddr, pool_waddr;
    logic [7:0]  pool_wdata;

    pool2x2 u_pool (
        .clk, .rst, .start(pool_start),
        .cfg_c (step == 3'd1 ? 5'd6  : 5'd16),
        .cfg_h (step == 3'd1 ? 6'd24 : 6'd8),
        .cfg_w (step == 3'd1 ? 6'd24 : 6'd8),
        .busy(pool_busy), .done(pool_done),
        .raddr(pool_raddr), .rdata(b_rdata),      // pooling always reads B
        .we(pool_we), .waddr(pool_waddr), .wdata(pool_wdata)
    );

    // =====================================================================
    // Buffer routing (ping-pong)
    // =====================================================================
    assign eng_rdata = src_is_a ? a_rdata : b_rdata;
    assign a_raddr   = eng_raddr;                              // only the engine reads A
    assign b_raddr   = step_is_pool ? pool_raddr : eng_raddr;  // pool or engine (fc2) reads B

    always_comb begin
        // buffer A: loader while loading; pool (pool1/pool2) or engine (fc2) while running
        if (state == S_LOAD) begin
            a_we = pix_accept;  a_waddr = {2'b00, pix_cnt};  a_wdata = s_data;
        end else if (step_is_pool) begin
            a_we = running && pool_we;  a_waddr = pool_waddr;  a_wdata = pool_wdata;
        end else begin
            a_we = running && dst_is_a && eng_we;  a_waddr = eng_waddr;  a_wdata = eng_wdata;
        end
        // buffer B: engine (conv1, conv2, fc1)
        b_we    = running && !step_is_pool && !dst_is_a && eng_we;
        b_waddr = eng_waddr;
        b_wdata = eng_wdata;
    end

    // =====================================================================
    // Controller FSM + argmax
    // =====================================================================
    logic [3:0]         am_i, am_best;
    logic signed [31:0] am_best_val;
    wire  signed [31:0] am_cur = eng_scores[32*am_i +: 32];
    wire                unit_done = step_is_pool ? pool_done : eng_done;

    always_ff @(posedge clk) begin
        if (rst) begin
            state <= S_LOAD; step <= '0; pix_cnt <= '0; unit_start <= 1'b0;
            am_i <= '0; am_best <= '0; am_best_val <= '0;
            done <= 1'b0; class_o <= '0; scores_o <= '0;
        end else begin
            unit_start <= 1'b0;
            done       <= 1'b0;
            case (state)
                S_LOAD: if (pix_accept) begin
                    if (pix_cnt == 10'd783) begin
                        pix_cnt <= '0;
                        step    <= 3'd0;
                        state   <= S_START;
                    end else
                        pix_cnt <= pix_cnt + 10'd1;
                end
                S_START: begin                    // pulse start for this step's unit
                    unit_start <= 1'b1;
                    state      <= S_WAIT;
                end
                S_WAIT: if (unit_done) begin
                    if (step == 3'd6) begin
                        am_i  <= 4'd1;            // score 0 is the first "best"
                        am_best <= '0;
                        am_best_val <= $signed(eng_scores[31:0]);
                        state <= S_ARGMAX;
                    end else begin
                        step  <= step + 3'd1;
                        state <= S_START;
                    end
                end
                S_ARGMAX: begin                   // one score per cycle
                    if (am_cur > am_best_val) begin      // strictly greater -> ties keep the lower index
                        am_best     <= am_i;
                        am_best_val <= am_cur;
                    end
                    if (am_i == 4'd9) state <= S_DONE;
                    else              am_i  <= am_i + 4'd1;
                end
                S_DONE: begin
                    class_o  <= am_best;
                    scores_o <= eng_scores[10*32-1:0];
                    done     <= 1'b1;
                    step     <= 3'd0;
                    state    <= S_LOAD;
                end
                default: state <= S_LOAD;
            endcase
        end
    end

    assign s_ready  = (state == S_LOAD);
    assign busy     = (state != S_LOAD);
    assign dbg_step = step;

endmodule
