// tb_ref_model.sv
// Checks the SystemVerilog reference model (tb/uvm/cnn_ref_pkg.sv) against the
// Python golden model's exported answers, BEFORE the UVM scoreboard trusts it.
// Same idea as golden_model.py --selftest: check the answer key first.
//
// Plusarg: +N=<images>  (default 100)

`timescale 1ns/1ps

module tb_ref_model;
    import cnn_ref_pkg::*;

    localparam string VDIR = "../../../mem/vectors/";
    localparam int    MAXIMG = 1004;

    logic [7:0]  imgs   [0:MAXIMG*784-1];
    logic [31:0] escore [0:MAXIMG*10-1];
    logic [3:0]  eclass [0:MAXIMG-1];

    initial begin
        int n;
        int errors;
        errors = 0;

        if (!$value$plusargs("N=%d", n)) n = 100;
        if (n > MAXIMG) n = MAXIMG;
        load("../../../mem/weights/");
        $readmemh({VDIR, "images.mem"},          imgs,   0, n*784 - 1);
        $readmemh({VDIR, "expected_scores.mem"}, escore, 0, n*10 - 1);
        $readmemh({VDIR, "expected_class.mem"},  eclass, 0, n - 1);

        for (int i = 0; i < n; i++) begin
            for (int p = 0; p < 784; p++) img_in[p] = imgs[i*784 + p];
            run();
            if (cls_out != eclass[i]) begin
                errors++;
                if (errors <= 5) $display("image %0d: class %0d, golden %0d", i, cls_out, eclass[i]);
            end
            for (int c = 0; c < 10; c++)
                if (scores_out[c] != int'($signed(escore[i*10 + c]))) begin
                    errors++;
                    if (errors <= 5) $display("image %0d: score[%0d] %0d, golden %0d", i, c, scores_out[c],
                                              int'($signed(escore[i*10 + c])));
                end
        end
        if (errors == 0) $display("PASS: SV reference model matches the Python golden model on %0d images", n);
        else             $display("FAIL: %0d mismatches", errors);
        $finish;
    end
endmodule
