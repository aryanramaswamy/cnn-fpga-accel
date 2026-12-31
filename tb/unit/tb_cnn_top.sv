// tb_cnn_top.sv
// End-to-end test of the whole accelerator (cnn_top) before we build the UVM
// testbench. Streams images in through the valid/ready port exactly like the
// UART will, and checks every result against the golden model.
//
// For each image:
//   * class_o and all 10 scores_o must equal expected_class.mem / expected_scores.mem
//   * accuracy vs. the true labels is counted (labels.txt; -1 = corner case, no label)
// Protocol checks the whole time:
//   * s_ready is 0 whenever busy is 1
//   * done is never high two cycles in a row
//   * class_o / scores_o only change right after done
//   * dbg_step walks 0,1,2,3,4,5,6 in order during each image
// Extra scenarios:
//   * s_valid is dropped at random (about 30% of cycles) while loading
//   * one reset in the MIDDLE of an inference; the next image must still be right
//
// Plusargs:  +N=<images to run>   (default 50; all exported = 1004)

`timescale 1ns/1ps

module tb_cnn_top;
    localparam string VDIR = "../../../mem/vectors/";
    localparam int    MAXIMG = 1004;

    logic clk = 0, rst = 1;
    always #5 clk = ~clk;

    logic             s_valid = 0, s_ready, busy, done;
    logic [7:0]       s_data = 0;
    logic [3:0]       class_o;
    logic [10*32-1:0] scores_o;
    logic [2:0]       dbg_step;

    cnn_top #(.WEIGHT_DIR("../../../mem/weights/")) dut (
        .clk, .rst, .s_valid, .s_ready, .s_data, .busy, .done, .class_o, .scores_o, .dbg_step);

    // ---------------- golden data ----------------
    logic [7:0]  imgs   [0:MAXIMG*784-1];
    logic [31:0] escore [0:MAXIMG*10-1];
    logic [3:0]  eclass [0:MAXIMG-1];
    int          label  [0:MAXIMG-1];

    int n_img, errors = 0, correct = 0, labeled = 0, proto_err = 0;
    int cycles_per_image = 0;

    // ---------------- protocol monitors (run every cycle) ----------------
    logic             done_q = 0;
    logic [3:0]       class_q;
    logic [10*32-1:0] scores_q;
    logic [2:0]       step_q = 0;
    always @(posedge clk) begin
        if (!rst) begin
            if (busy && s_ready) begin
                proto_err++; if (proto_err <= 3) $display("PROTOCOL: s_ready high while busy");
            end
            if (done && done_q) begin
                proto_err++; if (proto_err <= 3) $display("PROTOCOL: done high 2 cycles in a row");
            end
            if (!done && ((class_o !== class_q) || (scores_o !== scores_q))) begin
                proto_err++; if (proto_err <= 3) $display("PROTOCOL: result changed without done");
            end
            if (busy && dbg_step != step_q && dbg_step != step_q + 3'd1) begin
                proto_err++; if (proto_err <= 3) $display("PROTOCOL: dbg_step jumped %0d -> %0d", step_q, dbg_step);
            end
        end
        done_q   <= done;
        class_q  <= class_o;
        scores_q <= scores_o;
        step_q   <= busy ? dbg_step : 3'd0;
    end

    // ---------------- watchdog ----------------
    // If the accelerator ever hangs, end the test with a clear message instead
    // of simulating forever. One image needs ~45,000 busy cycles.
    int busy_cycles = 0;
    always @(posedge clk) begin
        busy_cycles = busy ? busy_cycles + 1 : 0;
        if (busy_cycles > 200000) begin
            $display("WATCHDOG: busy for 200000 cycles without done (stuck at dbg_step=%0d)", dbg_step);
            $display("FAIL: accelerator hung");
            $finish;
        end
    end

    // ---------------- drive one image, wait for the answer ----------------
    task automatic send_image(input int i, input bit reset_midway);
        int p = 0, t0, t, waitc = 0;
        bit accept;
        while (p < 784) begin
            @(negedge clk);
            s_valid = ($urandom_range(0, 9) < 7);          // ~70% of cycles valid
            s_data  = imgs[i*784 + p];
            // Decide "accepted?" from the values the DUT will see at the NEXT rising
            // edge (s_ready only changes on a clock edge, so it's stable here).
            // Checking s_ready AFTER the edge is wrong: on the 784th pixel the DUT
            // accepts it and drops s_ready at that same edge.
            #1 accept = s_valid && s_ready;
            @(posedge clk);
            if (accept) p++;
            if (++waitc > 100000) begin
                $display("TIMEOUT: image %0d stuck loading at pixel %0d", i, p); $display("FAIL"); $finish;
            end
        end
        @(negedge clk); s_valid = 0;
        t0 = $time;

        if (reset_midway) begin
            // let it get into conv2, then pull reset for 2 cycles
            waitc = 0;
            while (dbg_step != 3'd2) begin
                @(posedge clk);
                if (++waitc > 200000) begin $display("TIMEOUT waiting for conv2"); $display("FAIL"); $finish; end
            end
            repeat (100) @(posedge clk);
            @(negedge clk); rst = 1;
            repeat (2) @(posedge clk);
            @(negedge clk); rst = 0;
            if (busy !== 1'b0 || s_ready !== 1'b1) begin
                errors++; $display("  RESET: accelerator did not return to idle");
            end
            $display("  image %0d: reset in the middle of conv2 -> back to idle (result discarded)", i);
        end else begin
            // wait for done, but never forever
            waitc = 0;
            do begin
                @(posedge clk); #1;
                if (++waitc > 200000) begin
                    $display("TIMEOUT: image %0d, no done after 200000 cycles (dbg_step=%0d, busy=%0d)",
                             i, dbg_step, busy);
                    $display("FAIL"); $finish;
                end
            end while (!done);
            t = ($time - t0) / 10;
            cycles_per_image = t;

            if (class_o !== eclass[i]) begin
                errors++;
                if (errors <= 10) $display("  image %0d: CLASS MISMATCH got %0d exp %0d", i, class_o, eclass[i]);
            end
            for (int c = 0; c < 10; c++)
                if (scores_o[32*c +: 32] !== escore[i*10 + c]) begin
                    errors++;
                    if (errors <= 10) $display("  image %0d: SCORE MISMATCH class %0d got %0d exp %0d", i, c,
                                               $signed(scores_o[32*c +: 32]), $signed(escore[i*10 + c]));
                end
            if (label[i] >= 0) begin
                labeled++;
                if (class_o == label[i]) correct++;
            end
        end
    endtask

    initial begin
        int fd, r;
        if (!$value$plusargs("N=%d", n_img)) n_img = 50;
        if (n_img > MAXIMG) n_img = MAXIMG;

        $readmemh({VDIR, "images.mem"},          imgs,   0, n_img*784 - 1);
        $readmemh({VDIR, "expected_scores.mem"}, escore, 0, n_img*10 - 1);
        $readmemh({VDIR, "expected_class.mem"},  eclass, 0, n_img - 1);
        fd = $fopen({VDIR, "labels.txt"}, "r");
        for (int i = 0; i < n_img; i++) r = $fscanf(fd, "%d", label[i]);
        $fclose(fd);
        $display("Running %0d images through cnn_top", n_img);

        repeat (3) @(posedge clk);
        @(negedge clk); rst = 0;

        for (int i = 0; i < n_img; i++) begin
            send_image(i, (i == 3));                 // image 3: reset in the middle
            if (i == 3) send_image(i, 0);            // ...then send it again, normally
            if (i % 10 == 9) $display("  %0d images done, %0d errors", i + 1, errors);
        end

        $display("Cycles per image (end of load -> done): %0d", cycles_per_image);
        $display("Accuracy on labeled images: %0d / %0d", correct, labeled);
        $display("Protocol violations: %0d", proto_err);
        if (errors == 0 && proto_err == 0)
            $display("PASS: %0d images match the golden model bit for bit", n_img);
        else
            $display("FAIL: %0d mismatches, %0d protocol violations", errors, proto_err);
        $finish;
    end

endmodule
