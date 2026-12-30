// tb_memories.sv
// Self-checking unit test for the memories.
//
// Test 1  Read latency: data must appear exactly ONE cycle after the address.
// Test 2  Weight ROM (weights_p8.mem): every word, every lane, checked against
//         the PLAIN per-layer files (conv1_w.mem, ...). This independently
//         re-checks the Python packer, the ROM, and the address math
//         W_BASE + g*K + k that the controller will use.
// Test 3  Bias ROM (biases_p8.mem): same idea, against conv1_b.mem, ...
// Test 4  Feature-map RAM: fill all 4096 addresses, read them all back,
//         then write and read at the same time on different addresses.
//
// The .mem files are found relative to where the sim runs
// (build/unit/tb_memories/), the same way run_unit.bat runs every unit test.

`timescale 1ns/1ps

module tb_memories;
    import cnn_params_pkg::*;

    logic clk = 0;
    always #5 clk = ~clk;

    localparam string WDIR = "../../../mem/weights/";
    int errors = 0;

    // ------------------------------------------------------------------
    // Weight ROM: W_ROM_DEPTH words, P bytes each (lane 0 = lowest byte)
    // Bias ROM  : B_ROM_DEPTH words, P x 32 bits each
    // INIT_FILE tells each ROM which .mem file to load at time 0.
    // ------------------------------------------------------------------
    logic [$clog2(W_ROM_DEPTH)-1:0] w_addr = '0;
    logic [8*P-1:0]                 w_data;
    logic [$clog2(B_ROM_DEPTH)-1:0] b_addr = '0;
    logic [32*P-1:0]                b_data;

    rom_sync #(.WIDTH(8*P),  .DEPTH(W_ROM_DEPTH), .INIT_FILE({WDIR, W_ROM_FILE}))
        u_wrom (.clk, .addr(w_addr), .data(w_data));
    rom_sync #(.WIDTH(32*P), .DEPTH(B_ROM_DEPTH), .INIT_FILE({WDIR, B_ROM_FILE}))
        u_brom (.clk, .addr(b_addr), .data(b_data));

    // Feature-map RAM
    logic        we = 0;
    logic [11:0] waddr = '0, raddr = '0;
    logic [7:0]  wdata = '0, rdata;

    ram_sdp #(.WIDTH(8), .DEPTH(4096)) u_ram (.clk, .we, .waddr, .wdata, .raddr, .rdata);

    // Plain (unpacked) per-layer files, used as the independent answer key
    logic        [7:0]  wl [0:30719];   // big enough for fc1 (120 x 256)
    logic        [31:0] bl [0:119];

    // ------------------------------------------------------------------
    // Read one ROM word: set the address before the edge, sample after it.
    // ------------------------------------------------------------------
    task automatic read_w(input int a, output logic [8*P-1:0] d);
        @(negedge clk); w_addr = a;
        @(posedge clk); #1 d = w_data;
    endtask

    task automatic read_b(input int a, output logic [32*P-1:0] d);
        @(negedge clk); b_addr = a;
        @(posedge clk); #1 d = b_data;
    endtask

    // ------------------------------------------------------------------
    // Check one layer's slice of both ROMs against its plain files.
    // ------------------------------------------------------------------
    task automatic check_layer(input string name, input int n_out, input int K,
                               input int w_base, input int b_base, input int groups);
        logic [8*P-1:0]  wword;
        logic [32*P-1:0] bword;
        logic [7:0]      got8,  exp8;
        logic [31:0]     got32, exp32;
        int o, err0;
        err0 = errors;

        $readmemh({WDIR, name, "_w.mem"}, wl, 0, n_out*K - 1);
        $readmemh({WDIR, name, "_b.mem"}, bl, 0, n_out - 1);

        for (int g = 0; g < groups; g++) begin
            read_b(b_base + g, bword);
            for (int p = 0; p < P; p++) begin
                o     = g*P + p;
                got32 = bword[32*p +: 32];
                exp32 = (o < n_out) ? bl[o] : 32'h0;   // unused lanes hold 0
                if (got32 !== exp32) begin
                    errors++;
                    if (errors <= 10) $display("BIAS MISMATCH %s g=%0d lane=%0d: got %h exp %h",
                                               name, g, p, got32, exp32);
                end
            end
            for (int k = 0; k < K; k++) begin
                read_w(w_base + g*K + k, wword);
                for (int p = 0; p < P; p++) begin
                    o    = g*P + p;
                    got8 = wword[8*p +: 8];
                    exp8 = (o < n_out) ? wl[o*K + k] : 8'h00;
                    if (got8 !== exp8) begin
                        errors++;
                        if (errors <= 10) $display("WEIGHT MISMATCH %s g=%0d k=%0d lane=%0d: got %h exp %h",
                                                   name, g, k, p, got8, exp8);
                    end
                end
            end
        end
        $display("  %s %0d group(s) x K=%0d checked, %0d errors", name, groups, K, errors - err0);
    endtask

    // ------------------------------------------------------------------
    initial begin
        logic [8*P-1:0] d0, d1;
        logic [7:0]     exp;

        repeat (2) @(posedge clk);

        // ---------------- Test 1: read latency ----------------
        $display("Test 1: read latency");
        read_w(0, d0);                     // address 0, wait a full cycle
        @(negedge clk); w_addr = 1;        // change the address...
        #1 if (w_data !== d0) begin        // ...data must NOT change yet
            errors++; $display("  LATENCY ERROR: data changed before the clock edge");
        end
        @(posedge clk); #1 d1 = w_data;    // after the edge it shows address 1
        if (d1 !== u_wrom.mem[1]) begin
            errors++; $display("  LATENCY ERROR: data not updated one cycle after the address");
        end
        $display("  data appears exactly 1 cycle after the address: %s",
                 (errors == 0) ? "OK" : "FAILED");

        // ---------------- Tests 2 + 3: weight and bias ROMs ----------------
        $display("Test 2+3: packed weight and bias ROMs vs. plain per-layer files");
        check_layer("conv1", CONV1_N_OUT, CONV1_K, CONV1_W_BASE, CONV1_B_BASE, CONV1_GROUPS);
        check_layer("conv2", CONV2_N_OUT, CONV2_K, CONV2_W_BASE, CONV2_B_BASE, CONV2_GROUPS);
        check_layer("fc1",   FC1_N_OUT,   FC1_K,   FC1_W_BASE,   FC1_B_BASE,   FC1_GROUPS);
        check_layer("fc2",   FC2_N_OUT,   FC2_K,   FC2_W_BASE,   FC2_B_BASE,   FC2_GROUPS);
        check_layer("fc3",   FC3_N_OUT,   FC3_K,   FC3_W_BASE,   FC3_B_BASE,   FC3_GROUPS);

        // ---------------- Test 4: feature-map RAM ----------------
        $display("Test 4: feature-map RAM (4096 x 8)");
        // 4a: write every address with a pattern that differs per address
        for (int a = 0; a < 4096; a++) begin
            @(negedge clk); we = 1; waddr = a; wdata = (a * 37 + 11) & 8'hFF;
        end
        @(negedge clk); we = 0;
        // 4b: read every address back
        for (int a = 0; a < 4096; a++) begin
            @(negedge clk); raddr = a;
            @(posedge clk); #1;
            exp = (a * 37 + 11) & 8'hFF;
            if (rdata !== exp) begin
                errors++;
                if (errors <= 10) $display("  RAM MISMATCH addr %0d: got %h exp %h", a, rdata, exp);
            end
        end
        // 4c: write one address while reading a different one in the same cycle
        @(negedge clk); we = 1; waddr = 100; wdata = 8'hAB; raddr = 200;
        @(posedge clk); #1;
        if (rdata !== ((200 * 37 + 11) & 8'hFF)) begin
            errors++; $display("  RAM ERROR: simultaneous read of addr 200 returned %h", rdata);
        end
        @(negedge clk); we = 0; raddr = 100;
        @(posedge clk); #1;
        if (rdata !== 8'hAB) begin
            errors++; $display("  RAM ERROR: addr 100 should now be AB, got %h", rdata);
        end
        $display("  4096 writes + 4096 reads + simultaneous read/write checked");

        if (errors == 0) $display("PASS: all memory tests match");
        else             $display("FAIL: %0d errors", errors);
        $finish;
    end

endmodule
