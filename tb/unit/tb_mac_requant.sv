// tb_mac_requant.sv
// Self-checking unit test for mac_lane + requant.
//
// Reads test cases made by python/gen_unit_vectors.py. For each case it:
//   1. feeds K (weight, act) pairs into mac_lane, one per clock
//      (first = 1 on the first pair so the sum starts from the bias)
//   2. checks the 32-bit accumulator against the golden model
//   3. checks requant's 8-bit output against the golden model
// and prints PASS or FAIL with a count of mismatches.
//
// The vector file path comes from a plusarg:  +VEC=<path>

`timescale 1ns/1ps

module tb_mac_requant;

    // ---------------- DUT signals ----------------
    logic               clk = 0;
    logic               rst;
    logic               en, first;
    logic signed [7:0]  weight;
    logic        [7:0]  act;
    logic signed [31:0] bias;
    logic signed [31:0] acc;
    logic        [4:0]  shift;
    logic        [7:0]  out;

    always #5 clk = ~clk;   // 10 ns period = 100 MHz

    mac_lane u_lane (.clk, .rst, .en, .first, .weight, .act, .bias, .acc);
    requant  u_rq   (.acc, .shift, .out);

    // ---------------- test ----------------
    int    fd, n_cases, K, sh, w_i, a_i, exp_out, n;
    int    b_i, exp_acc;           // int = 32-bit signed, matches int32
    int    errors = 0;
    string vec;

    initial begin
        // Default = where the file is when the sim runs from build/unit/tb_mac_requant/
        if (!$value$plusargs("VEC=%s", vec))
            vec = "../../../mem/unit/mac_requant_vectors.txt";
        fd = $fopen(vec, "r");
        if (fd == 0) begin
            $display("FATAL: cannot open %s", vec);
            $finish;
        end
        n = $fscanf(fd, "%d", n_cases);
        $display("Running %0d cases from %s", n_cases, vec);

        // reset for 2 cycles
        rst = 1; en = 0; first = 0; weight = 0; act = 0; bias = 0; shift = 1;
        repeat (2) @(posedge clk);
        rst = 0;

        for (int c = 0; c < n_cases; c++) begin
            n = $fscanf(fd, "%d %d %d %d %d", K, sh, b_i, exp_acc, exp_out);
            bias  = b_i;
            shift = sh[4:0];

            // feed K pairs, one per cycle. Change inputs on the FALLING edge
            // so they're stable when the DUT samples on the rising edge.
            for (int k = 0; k < K; k++) begin
                n = $fscanf(fd, "%d %d", w_i, a_i);
                @(negedge clk);
                en     = 1;
                first  = (k == 0);
                weight = w_i[7:0];
                act    = a_i[7:0];
            end
            @(negedge clk);
            en = 0; first = 0;     // the last MAC happened on the rising edge just before this

            // acc is now final; requant is combinational, so out is ready too
            #1;
            if (acc !== exp_acc || out !== exp_out[7:0]) begin
                errors++;
                if (errors <= 10)
                    $display("MISMATCH case %0d: K=%0d shift=%0d  acc=%0d (exp %0d)  out=%0d (exp %0d)",
                             c, K, sh, acc, exp_acc, out, exp_out);
            end
        end
        $fclose(fd);

        if (errors == 0) $display("PASS: all %0d cases match the golden model", n_cases);
        else             $display("FAIL: %0d of %0d cases mismatched", errors, n_cases);
        $finish;
    end

endmodule
