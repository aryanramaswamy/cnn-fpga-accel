// tb_pool.sv
// Self-checking unit test for pool2x2, connected to two real ram_sdp buffers
// exactly the way it will be in the accelerator (source RAM -> pool -> dest RAM).
//
// Tests
//   1. Real data, pool1: conv1 output of 5 MNIST images -> compare with the
//      golden model's pool1 output (mem/vectors/layers/img{i}_pool1.mem)
//   2. Real data, pool2: conv2 output -> golden pool2
//   3. Random data on several shapes (including the smallest, 1x2x2, and a
//      non-square one); expected values from a simple reference loop below
// Every test also checks:
//   * write monitor: while the pass runs, the pool writes EXACTLY once per
//     output, at addresses 0, 1, 2, ... in order (catches extra writes that
//     a final-contents check alone can't see)
//   * no stray writes: destination addresses past the last output still hold
//     the 0xEE pattern we filled them with
//   * timing: start -> done takes exactly 4*outputs + 2 cycles

`timescale 1ns/1ps

module tb_pool;

    logic clk = 0, rst = 1;
    always #5 clk = ~clk;

    // ---------------- source RAM: written by the TB, read by the pool ----------------
    logic        src_we = 0;
    logic [11:0] src_waddr = '0, src_raddr;
    logic [7:0]  src_wdata = '0, src_rdata;
    ram_sdp u_src (.clk, .we(src_we), .waddr(src_waddr), .wdata(src_wdata),
                   .raddr(src_raddr), .rdata(src_rdata));

    // ---------------- destination RAM: written by the pool (or TB), read by the TB ----------------
    logic        pool_we, tb_dst_we = 0;
    logic [11:0] pool_waddr, tb_dst_waddr = '0, dst_raddr = '0;
    logic [7:0]  pool_wdata, tb_dst_wdata = '0, dst_rdata;
    logic        tb_owns_dst = 1;       // 1 = TB drives the write port, 0 = pool does
    ram_sdp u_dst (.clk,
                   .we   (tb_owns_dst ? tb_dst_we    : pool_we),
                   .waddr(tb_owns_dst ? tb_dst_waddr : pool_waddr),
                   .wdata(tb_owns_dst ? tb_dst_wdata : pool_wdata),
                   .raddr(dst_raddr), .rdata(dst_rdata));

    // ---------------- DUT ----------------
    logic       start = 0, busy, done;
    logic [4:0] cfg_c = '0;
    logic [5:0] cfg_h = '0, cfg_w = '0;
    pool2x2 dut (.clk, .rst, .start, .cfg_c, .cfg_h, .cfg_w, .busy, .done,
                 .raddr(src_raddr), .rdata(src_rdata),
                 .we(pool_we), .waddr(pool_waddr), .wdata(pool_wdata));

    // ---------------- test data ----------------
    logic [7:0] src_arr [0:4095];
    logic [7:0] exp_arr [0:4095];
    int errors = 0, tests = 0;
    localparam string LDIR = "../../../mem/vectors/layers/";   // when run from build/unit/tb_pool/

    // ---------------- write monitor ----------------
    // Watches the pool's write port on every clock edge during a pass.
    int wr_count, wr_errors;
    always @(posedge clk) begin
        if (!tb_owns_dst && pool_we) begin
            if (pool_waddr !== wr_count[11:0]) begin
                wr_errors++;
                if (wr_errors <= 3)
                    $display("  WRITE MONITOR: write #%0d went to addr %0d (expected %0d)",
                             wr_count, pool_waddr, wr_count);
            end
            wr_count++;
        end
    end

    // Reference model: plain loops, same address formula as the spec
    task automatic ref_pool(input int C, input int H, input int W);
        int HO = H / 2, WO = W / 2, m, v;
        for (int ch = 0; ch < C; ch++)
            for (int yy = 0; yy < HO; yy++)
                for (int xx = 0; xx < WO; xx++) begin
                    m = 0;
                    for (int dy = 0; dy < 2; dy++)
                        for (int dx = 0; dx < 2; dx++) begin
                            v = src_arr[ch*H*W + (2*yy+dy)*W + (2*xx+dx)];
                            if (v > m) m = v;
                        end
                    exp_arr[ch*HO*WO + yy*WO + xx] = m;
                end
    endtask

    // Load src_arr into the source RAM, and fill the destination with 0xEE
    task automatic load_rams(input int n_in);
        for (int a = 0; a < n_in; a++) begin
            @(negedge clk); src_we = 1; src_waddr = a; src_wdata = src_arr[a];
        end
        @(negedge clk); src_we = 0;
        tb_owns_dst = 1;
        for (int a = 0; a < 4096; a++) begin
            @(negedge clk); tb_dst_we = 1; tb_dst_waddr = a; tb_dst_wdata = 8'hEE;
        end
        @(negedge clk); tb_dst_we = 0;
    endtask

    // Run one pooling pass and check everything
    task automatic run_and_check(input string name, input int C, input int H, input int W);
        int n_out = C * (H/2) * (W/2), cycles = 0, err0 = errors;
        load_rams(C * H * W);
        wr_count = 0; wr_errors = 0;
        tb_owns_dst = 0;

        @(negedge clk); start = 1; cfg_c = C; cfg_h = H; cfg_w = W;
        @(negedge clk); start = 0;
        cycles = 1;
        while (!done) begin
            @(negedge clk); cycles++;
            if (cycles > 20000) begin $display("TIMEOUT in %s", name); $finish; end
        end
        tb_owns_dst = 1;

        // timing check
        if (cycles != 4*n_out + 2) begin
            errors++;
            $display("  %s: TIMING ERROR start->done = %0d cycles, expected %0d", name, cycles, 4*n_out + 2);
        end
        // write-monitor check: one write per output, in order
        if (wr_count != n_out || wr_errors != 0) begin
            errors += (wr_errors > 0) ? wr_errors : 1;
            $display("  %s: WRITE ERROR %0d writes (expected %0d), %0d out of order",
                     name, wr_count, n_out, wr_errors);
        end
        // data check: the real outputs, then 16 addresses past the end
        for (int a = 0; a < n_out + 16 && a < 4096; a++) begin
            @(negedge clk); dst_raddr = a;
            @(posedge clk); #1;
            if (a < n_out ? (dst_rdata !== exp_arr[a]) : (dst_rdata !== 8'hEE)) begin
                errors++;
                if (errors - err0 <= 5)
                    $display("  %s: MISMATCH addr %0d got %0d exp %0d%s", name, a, dst_rdata,
                             a < n_out ? exp_arr[a] : 8'hEE, a < n_out ? "" : " (stray write!)");
            end
        end
        tests++;
        $display("  %-22s C=%0d %0dx%0d -> %0d outputs, %0d cycles, %0d errors",
                 name, C, H, W, n_out, cycles, errors - err0);
    endtask

    task automatic random_test(input int C, input int H, input int W);
        for (int a = 0; a < 4096; a++) src_arr[a] = $urandom_range(0, 255);
        ref_pool(C, H, W);
        run_and_check($sformatf("random %0dx%0dx%0d", C, H, W), C, H, W);
    endtask

    initial begin
        repeat (3) @(posedge clk);
        @(negedge clk); rst = 0;

        $display("Test 1: pool1 on real conv1 outputs (golden model)");
        for (int i = 0; i < 5; i++) begin
            $readmemh($sformatf("%simg%0d_conv1.mem", LDIR, i), src_arr, 0, 6*24*24 - 1);
            $readmemh($sformatf("%simg%0d_pool1.mem", LDIR, i), exp_arr, 0, 6*12*12 - 1);
            run_and_check($sformatf("img%0d pool1", i), 6, 24, 24);
        end

        $display("Test 2: pool2 on real conv2 outputs (golden model)");
        for (int i = 0; i < 5; i++) begin
            $readmemh($sformatf("%simg%0d_conv2.mem", LDIR, i), src_arr, 0, 16*8*8 - 1);
            $readmemh($sformatf("%simg%0d_pool2.mem", LDIR, i), exp_arr, 0, 16*4*4 - 1);
            run_and_check($sformatf("img%0d pool2", i), 16, 8, 8);
        end

        $display("Test 3: random data, several shapes (reference loop)");
        random_test(6, 24, 24);     // pool1 shape
        random_test(16, 8, 8);      // pool2 shape
        random_test(1, 2, 2);       // smallest possible
        random_test(3, 6, 4);       // not square
        random_test(2, 10, 30);     // wide

        if (errors == 0) $display("PASS: all %0d pooling passes match", tests);
        else             $display("FAIL: %0d errors in %0d pooling passes", errors, tests);
        $finish;
    end

endmodule
