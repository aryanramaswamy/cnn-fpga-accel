// tb_mac_engine.sv
// Self-checking unit test for mac_engine, wired to the REAL memories:
// source RAM -> engine (with weight + bias ROMs loaded from your .mem files) -> dest RAM.
//
// For each of 5 test images, runs all 5 MAC layers ONE AT A TIME, each fed with
// the golden model's input for that layer, and compares the result with the
// golden model's output for that layer:
//     conv1: image  -> conv1      conv2: pool1 -> conv2
//     fc1  : pool2  -> fc1        fc2  : fc1   -> fc2
//     fc3  : fc2    -> 10 int32 scores (no writes, captured in scores_flat)
// Checks on every run:
//   * every output value matches the golden model
//   * write monitor: every output address written EXACTLY once, nothing else
//   * no stray writes past the end (0xEE filler untouched)
//   * cycle count = positions * groups * K + fixed pipeline/drain overhead

`timescale 1ns/1ps

module tb_mac_engine;
    import cnn_params_pkg::*;

    localparam string WDIR = "../../../mem/weights/";
    localparam string LDIR = "../../../mem/vectors/layers/";

    logic clk = 0, rst = 1;
    always #5 clk = ~clk;

    // ---------------- memories ----------------
    logic        src_we = 0;
    logic [11:0] src_waddr = '0, src_raddr;
    logic [7:0]  src_wdata = '0, src_rdata;
    ram_sdp u_src (.clk, .we(src_we), .waddr(src_waddr), .wdata(src_wdata),
                   .raddr(src_raddr), .rdata(src_rdata));

    logic        eng_we, tb_dst_we = 0, tb_owns_dst = 1;
    logic [11:0] eng_waddr, tb_dst_waddr = '0, dst_raddr = '0;
    logic [7:0]  eng_wdata, tb_dst_wdata = '0, dst_rdata;
    ram_sdp u_dst (.clk,
                   .we   (tb_owns_dst ? tb_dst_we    : eng_we),
                   .waddr(tb_owns_dst ? tb_dst_waddr : eng_waddr),
                   .wdata(tb_owns_dst ? tb_dst_wdata : eng_wdata),
                   .raddr(dst_raddr), .rdata(dst_rdata));

    logic [$clog2(W_ROM_DEPTH)-1:0] w_addr;
    logic [8*P-1:0]                 w_data;
    logic [$clog2(B_ROM_DEPTH)-1:0] b_addr;
    logic [32*P-1:0]                b_data;
    rom_sync #(.WIDTH(8*P),  .DEPTH(W_ROM_DEPTH), .INIT_FILE({WDIR, W_ROM_FILE}))
        u_wrom (.clk, .addr(w_addr), .data(w_data));
    rom_sync #(.WIDTH(32*P), .DEPTH(B_ROM_DEPTH), .INIT_FILE({WDIR, B_ROM_FILE}))
        u_brom (.clk, .addr(b_addr), .data(b_data));

    // ---------------- DUT ----------------
    logic        start = 0, busy, done;
    logic        cfg_conv = 0, cfg_requant = 0;
    logic [5:0]  cfg_win = 0, cfg_hout = 0, cfg_wout = 0;
    logic [11:0] cfg_hwin = 0;
    logic [7:0]  cfg_nout = 0;
    logic [8:0]  cfg_k = 0;
    logic [4:0]  cfg_groups = 0, cfg_shift = 0;
    logic [$clog2(W_ROM_DEPTH)-1:0] cfg_wbase = 0;
    logic [$clog2(B_ROM_DEPTH)-1:0] cfg_bbase = 0;
    logic [16*32-1:0] scores_flat;

    mac_engine dut (
        .clk, .rst, .start, .cfg_conv, .cfg_win, .cfg_hwin, .cfg_hout, .cfg_wout,
        .cfg_nout, .cfg_k, .cfg_groups, .cfg_wbase, .cfg_bbase, .cfg_shift, .cfg_requant,
        .busy, .done,
        .src_raddr, .src_rdata, .w_addr, .w_data, .b_addr, .b_data,
        .dst_we(eng_we), .dst_waddr(eng_waddr), .dst_wdata(eng_wdata), .scores_flat);

    // ---------------- data + bookkeeping ----------------
    logic [7:0]  in_arr  [0:4095];
    logic [7:0]  exp_arr [0:4095];
    logic [31:0] exp_scores [0:9];
    bit          written [0:4095];
    int errors = 0, runs = 0, total_cycles = 0;
    int wr_count, wr_bad;

    // Write monitor: each engine write must hit a new address inside the output range
    int n_expected;
    always @(posedge clk) begin
        if (!tb_owns_dst && eng_we) begin
            if (eng_waddr >= n_expected || written[eng_waddr]) begin
                wr_bad++;
                if (wr_bad <= 3)
                    $display("  WRITE MONITOR: bad write to addr %0d (%s)", eng_waddr,
                             eng_waddr >= n_expected ? "out of range" : "written twice");
            end
            written[eng_waddr] = 1;
            wr_count++;
        end
    end

    task automatic load_src(input int n);
        for (int a = 0; a < n; a++) begin
            @(negedge clk); src_we = 1; src_waddr = a; src_wdata = in_arr[a];
        end
        @(negedge clk); src_we = 0;
        tb_owns_dst = 1;
        for (int a = 0; a < 4096; a++) begin
            @(negedge clk); tb_dst_we = 1; tb_dst_waddr = a; tb_dst_wdata = 8'hEE;
            written[a] = 0;
        end
        @(negedge clk); tb_dst_we = 0;
    endtask

    // Run one layer. n_out_vals = number of 8-bit outputs (0 for fc3).
    task automatic run_layer(input string name, input bit conv, input int win, input int hwin,
                             input int hout, input int wout, input int nout, input int k,
                             input int groups, input int wbase, input int bbase,
                             input int shift, input bit req, input int n_in);
        int n_out_vals = req ? nout * hout * wout : 0;
        int cycles, err0 = errors, issue_cycles;
        logic [31:0] got;

        load_src(n_in);
        n_expected = n_out_vals; wr_count = 0; wr_bad = 0;
        tb_owns_dst = 0;

        @(negedge clk);
        start = 1; cfg_conv = conv; cfg_win = win; cfg_hwin = hwin; cfg_hout = hout;
        cfg_wout = wout; cfg_nout = nout; cfg_k = k; cfg_groups = groups;
        cfg_wbase = wbase; cfg_bbase = bbase; cfg_shift = shift; cfg_requant = req;
        @(negedge clk); start = 0; cycles = 1;
        while (!done) begin
            @(negedge clk); cycles++;
            if (cycles > 200000) begin $display("TIMEOUT in %s", name); $finish; end
        end
        tb_owns_dst = 1;
        total_cycles += cycles;

        // ---- write monitor results ----
        if (wr_count != n_out_vals || wr_bad != 0) begin
            errors++;
            $display("  %s: WRITE ERROR %0d writes (expected %0d), %0d bad", name, wr_count, n_out_vals, wr_bad);
        end

        // ---- values ----
        if (req) begin
            for (int a = 0; a < n_out_vals + 16; a++) begin
                @(negedge clk); dst_raddr = a;
                @(posedge clk); #1;
                if (a < n_out_vals ? (dst_rdata !== exp_arr[a]) : (dst_rdata !== 8'hEE)) begin
                    errors++;
                    if (errors - err0 <= 5)
                        $display("  %s: MISMATCH addr %0d got %0d exp %0d%s", name, a, dst_rdata,
                                 a < n_out_vals ? exp_arr[a] : 8'hEE, a < n_out_vals ? "" : " (stray write)");
                end
            end
        end else begin
            for (int i = 0; i < 10; i++) begin
                got = scores_flat[32*i +: 32];
                if (got !== exp_scores[i]) begin
                    errors++;
                    $display("  %s: SCORE MISMATCH class %0d got %0d exp %0d", name, i,
                             $signed(got), $signed(exp_scores[i]));
                end
            end
        end

        // ---- timing: issue cycles + pipeline (2) + last group's drain + done (2) ----
        issue_cycles = hout * wout * groups * k;
        begin
            int last_n = nout - (groups - 1) * P;
            int expected = issue_cycles + 2 + (req ? last_n : 0) + 2;
            if (cycles != expected) begin
                errors++;
                $display("  %s: TIMING %0d cycles, expected %0d", name, cycles, expected);
            end
        end

        runs++;
        $display("  %-12s %6d cycles  %0d errors", name, cycles, errors - err0);
    endtask

    initial begin
        repeat (3) @(posedge clk);
        @(negedge clk); rst = 0;

        for (int i = 0; i < 5; i++) begin
            $display("Image %0d:", i);

            $readmemh($sformatf("%simg%0d_input.mem", LDIR, i), in_arr,  0, 783);
            $readmemh($sformatf("%simg%0d_conv1.mem", LDIR, i), exp_arr, 0, 6*24*24 - 1);
            run_layer("conv1", 1, 28, 784, 24, 24, CONV1_N_OUT, CONV1_K, CONV1_GROUPS,
                      CONV1_W_BASE, CONV1_B_BASE, CONV1_SHIFT, 1, 784);

            $readmemh($sformatf("%simg%0d_pool1.mem", LDIR, i), in_arr,  0, 6*12*12 - 1);
            $readmemh($sformatf("%simg%0d_conv2.mem", LDIR, i), exp_arr, 0, 16*8*8 - 1);
            run_layer("conv2", 1, 12, 144, 8, 8, CONV2_N_OUT, CONV2_K, CONV2_GROUPS,
                      CONV2_W_BASE, CONV2_B_BASE, CONV2_SHIFT, 1, 6*12*12);

            $readmemh($sformatf("%simg%0d_pool2.mem", LDIR, i), in_arr,  0, 255);
            $readmemh($sformatf("%simg%0d_fc1.mem",   LDIR, i), exp_arr, 0, 119);
            run_layer("fc1", 0, 1, 1, 1, 1, FC1_N_OUT, FC1_K, FC1_GROUPS,
                      FC1_W_BASE, FC1_B_BASE, FC1_SHIFT, 1, 256);

            $readmemh($sformatf("%simg%0d_fc1.mem",   LDIR, i), in_arr,  0, 119);
            $readmemh($sformatf("%simg%0d_fc2.mem",   LDIR, i), exp_arr, 0, 83);
            run_layer("fc2", 0, 1, 1, 1, 1, FC2_N_OUT, FC2_K, FC2_GROUPS,
                      FC2_W_BASE, FC2_B_BASE, FC2_SHIFT, 1, 120);

            $readmemh($sformatf("%simg%0d_fc2.mem",    LDIR, i), in_arr,     0, 83);
            $readmemh($sformatf("%simg%0d_scores.mem", LDIR, i), exp_scores, 0, 9);
            run_layer("fc3 (scores)", 0, 1, 1, 1, 1, FC3_N_OUT, FC3_K, FC3_GROUPS,
                      FC3_W_BASE, FC3_B_BASE, 1, 0, 84);
        end

        $display("MAC cycles for one full image: %0d (5 layers)", total_cycles / 5);
        if (errors == 0) $display("PASS: all %0d layer runs match the golden model", runs);
        else             $display("FAIL: %0d errors in %0d layer runs", errors, runs);
        $finish;
    end

endmodule
