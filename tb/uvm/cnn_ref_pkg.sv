// cnn_ref_pkg.sv
// Reference model of the int8 LeNet-5, written as plain SystemVerilog loops.
// It follows design spec section 4 (the same math as python/golden_model.py),
// but shares NO code with the RTL: no lanes, no pipeline, no packed ROM.
// The UVM scoreboard uses it to predict the answer for ANY image, including
// random images that were never exported from Python.
//
// It reads the PLAIN per-layer weight files (conv1_w.mem, conv1_b.mem, ...)
// and the per-layer shifts from cnn_params_pkg.
//
// Usage:
//   cnn_ref_pkg::load("../../../mem/weights/");     // once
//   cnn_ref_pkg::img_in[i] = pixel;                 // fill all 784 pixels
//   cnn_ref_pkg::run();                             // compute
//   cnn_ref_pkg::scores_out[c], cnn_ref_pkg::cls_out  // read the answer
// (Inputs/outputs are package arrays instead of function ports so the same
//  file also works in Icarus Verilog, which can't pass arrays to functions.)

`timescale 1ns/1ps

package cnn_ref_pkg;
    import cnn_params_pkg::*;

    // ---------------- weights (int8) and biases (int32), plain layout ----------------
    logic [7:0]  w_conv1 [0:150-1];     logic [31:0] b_conv1 [0:6-1];
    logic [7:0]  w_conv2 [0:2400-1];    logic [31:0] b_conv2 [0:16-1];
    logic [7:0]  w_fc1   [0:30720-1];   logic [31:0] b_fc1   [0:120-1];
    logic [7:0]  w_fc2   [0:10080-1];   logic [31:0] b_fc2   [0:84-1];
    logic [7:0]  w_fc3   [0:840-1];     logic [31:0] b_fc3   [0:10-1];

    // ---------------- inputs / outputs ----------------
    logic [7:0] img_in     [0:784-1];
    int         scores_out [0:10-1];
    int         cls_out;

    // ---------------- intermediate results (activations kept as int) ----------------
    int a_in  [0:784-1];
    int c1    [0:6*24*24-1];   int p1 [0:6*12*12-1];
    int c2    [0:16*8*8-1];    int p2 [0:256-1];
    int f1    [0:120-1];       int f2 [0:84-1];

    function automatic void load(string dir);
        $readmemh({dir, "conv1_w.mem"}, w_conv1);  $readmemh({dir, "conv1_b.mem"}, b_conv1);
        $readmemh({dir, "conv2_w.mem"}, w_conv2);  $readmemh({dir, "conv2_b.mem"}, b_conv2);
        $readmemh({dir, "fc1_w.mem"},   w_fc1);    $readmemh({dir, "fc1_b.mem"},   b_fc1);
        $readmemh({dir, "fc2_w.mem"},   w_fc2);    $readmemh({dir, "fc2_b.mem"},   b_fc2);
        $readmemh({dir, "fc3_w.mem"},   w_fc3);    $readmemh({dir, "fc3_b.mem"},   b_fc3);
    endfunction

    // int8 / int32 stored as raw bits -> signed int
    function automatic int s8(logic [7:0] v);   return int'($signed(v)); endfunction
    function automatic int s32(logic [31:0] v); return int'($signed(v)); endfunction

    // Spec 4.3: round half up, arithmetic shift, clamp to 0..255
    function automatic int requant(int acc, int shift);
        longint r;
        r = (longint'(acc) + (longint'(1) << (shift - 1))) >>> shift;
        if (r < 0)   return 0;
        if (r > 255) return 255;
        return int'(r);
    endfunction

    function automatic int max4(int a, int b, int c, int d);
        int m = a;
        if (b > m) m = b;
        if (c > m) m = c;
        if (d > m) m = d;
        return m;
    endfunction

    // ---------------- the whole network ----------------
    function automatic void run();
        int acc;
        for (int i = 0; i < 784; i++) a_in[i] = int'(img_in[i]);  // 0..255, as int (signed math below)

        // conv1: 1x28x28 -> 6x24x24
        for (int o = 0; o < 6; o++)
            for (int y = 0; y < 24; y++)
                for (int x = 0; x < 24; x++) begin
                    acc = s32(b_conv1[o]);
                    for (int ky = 0; ky < 5; ky++)
                        for (int kx = 0; kx < 5; kx++)
                            acc += s8(w_conv1[o*25 + ky*5 + kx]) * a_in[(y+ky)*28 + (x+kx)];
                    c1[o*576 + y*24 + x] = requant(acc, CONV1_SHIFT);
                end
        // pool1: 6x24x24 -> 6x12x12
        for (int c = 0; c < 6; c++)
            for (int y = 0; y < 12; y++)
                for (int x = 0; x < 12; x++)
                    p1[c*144 + y*12 + x] = max4(c1[c*576 + (2*y)*24   + 2*x], c1[c*576 + (2*y)*24   + 2*x+1],
                                                c1[c*576 + (2*y+1)*24 + 2*x], c1[c*576 + (2*y+1)*24 + 2*x+1]);
        // conv2: 6x12x12 -> 16x8x8
        for (int o = 0; o < 16; o++)
            for (int y = 0; y < 8; y++)
                for (int x = 0; x < 8; x++) begin
                    acc = s32(b_conv2[o]);
                    for (int c = 0; c < 6; c++)
                        for (int ky = 0; ky < 5; ky++)
                            for (int kx = 0; kx < 5; kx++)
                                acc += s8(w_conv2[o*150 + c*25 + ky*5 + kx]) * p1[c*144 + (y+ky)*12 + (x+kx)];
                    c2[o*64 + y*8 + x] = requant(acc, CONV2_SHIFT);
                end
        // pool2: 16x8x8 -> 16x4x4 (= the 256 fc1 inputs, channel -> row -> col)
        for (int c = 0; c < 16; c++)
            for (int y = 0; y < 4; y++)
                for (int x = 0; x < 4; x++)
                    p2[c*16 + y*4 + x] = max4(c2[c*64 + (2*y)*8   + 2*x], c2[c*64 + (2*y)*8   + 2*x+1],
                                              c2[c*64 + (2*y+1)*8 + 2*x], c2[c*64 + (2*y+1)*8 + 2*x+1]);
        // fc1: 256 -> 120
        for (int o = 0; o < 120; o++) begin
            acc = s32(b_fc1[o]);
            for (int i = 0; i < 256; i++) acc += s8(w_fc1[o*256 + i]) * p2[i];
            f1[o] = requant(acc, FC1_SHIFT);
        end
        // fc2: 120 -> 84
        for (int o = 0; o < 84; o++) begin
            acc = s32(b_fc2[o]);
            for (int i = 0; i < 120; i++) acc += s8(w_fc2[o*120 + i]) * f1[i];
            f2[o] = requant(acc, FC2_SHIFT);
        end
        // fc3: 84 -> 10 raw scores, then argmax (ties -> lower index)
        cls_out = 0;
        for (int o = 0; o < 10; o++) begin
            acc = s32(b_fc3[o]);
            for (int i = 0; i < 84; i++) acc += s8(w_fc3[o*84 + i]) * f2[i];
            scores_out[o] = acc;
            if (acc > scores_out[cls_out]) cls_out = o;
        end
    endfunction

endpackage
