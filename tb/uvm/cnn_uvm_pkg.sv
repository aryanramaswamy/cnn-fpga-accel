// cnn_uvm_pkg.sv
// All UVM classes for verifying cnn_top.
//
//   cnn_item         one image to send (pixels + how often s_valid drops)
//   cnn_result       one answer from the DUT (class + 10 scores + cycles)
//   mnist_seq        real MNIST test images from mem/vectors/
//   random_seq       generated images: noise, sparse strokes, corner cases
//   cnn_driver       drives the pixel stream through the valid/ready handshake
//   cnn_in_monitor   records the pixels the DUT actually ACCEPTED
//   cnn_out_monitor  records every result (on done)
//   cnn_in_agent     sequencer + driver + input monitor
//   cnn_scoreboard   predicts each answer with cnn_ref_pkg and compares
//   cnn_env          agent + output monitor + scoreboard
//   tests            mnist_test, random_test, full_test
//
// Data flow:   sequence -> sequencer -> driver -> DUT -> monitors -> scoreboard
//                                         \___ "what was sent" ___/

`timescale 1ns/1ps

package cnn_uvm_pkg;
    import uvm_pkg::*;
    `include "uvm_macros.svh"

    localparam string WEIGHT_DIR = "../../../mem/weights/";   // sim runs in build/uvm/sim/
    localparam string VEC_DIR    = "../../../mem/vectors/";

    // MNIST images + labels, loaded once by mnist_seq (kept at package level:
    // large static arrays inside classes are a weak spot for some compilers)
    localparam int MNIST_MAX = 1000;     // real MNIST images in images.mem (4 corner cases follow)
    logic [7:0] mnist_imgs   [0:MNIST_MAX*784-1];
    int         mnist_labels [0:MNIST_MAX-1];
    bit         mnist_loaded = 0;

    // =====================================================================
    // Transactions
    // =====================================================================
    class cnn_item extends uvm_sequence_item;
        rand bit [7:0]    pixels [784];
        rand int unsigned gap_pct;          // % of cycles the driver holds s_valid low
        int    img_id = -1;                 // MNIST index, -1 = generated
        int    label  = -1;                 // true digit, -1 = unknown
        string kind   = "mnist";

        constraint c_gap {
            gap_pct <= 60;
            gap_pct dist { 0 := 30, [1:30] := 50, [31:60] := 20 };
        }

        `uvm_object_utils(cnn_item)
        function new(string name = "cnn_item"); super.new(name); endfunction

        function string convert2string();
            return $sformatf("%s id=%0d label=%0d gap=%0d%%", kind, img_id, label, gap_pct);
        endfunction
    endclass

    class cnn_result extends uvm_sequence_item;
        int cls;
        int scores [10];
        int cycles;                         // busy cycles for this image
        `uvm_object_utils(cnn_result)
        function new(string name = "cnn_result"); super.new(name); endfunction
    endclass

    typedef uvm_sequencer #(cnn_item) cnn_sequencer;

    // =====================================================================
    // Sequences
    // =====================================================================
    class mnist_seq extends uvm_sequence #(cnn_item);
        `uvm_object_utils(mnist_seq)
        int n_images = 100;

        function new(string name = "mnist_seq"); super.new(name); endfunction

        function void load_files();          // fills the package arrays once
            int fd, r;
            if (mnist_loaded) return;
            $readmemh({VEC_DIR, "images.mem"}, mnist_imgs, 0, MNIST_MAX*784 - 1);
            fd = $fopen({VEC_DIR, "labels.txt"}, "r");
            if (fd == 0) `uvm_fatal("MNIST", "cannot open labels.txt - run python/export_mem.py")
            for (int i = 0; i < MNIST_MAX; i++) r = $fscanf(fd, "%d", mnist_labels[i]);
            $fclose(fd);
            mnist_loaded = 1;
        endfunction

        task body();
            cnn_item it;
            int idx;
            load_files();
            for (int i = 0; i < n_images; i++) begin
                idx = i % MNIST_MAX;
                it = cnn_item::type_id::create($sformatf("mnist_%0d", idx));
                start_item(it);
                if (!it.randomize(gap_pct)) `uvm_error("RAND", "gap randomization failed")
                for (int p = 0; p < 784; p++) it.pixels[p] = mnist_imgs[idx*784 + p];
                it.img_id = idx;
                it.label  = mnist_labels[idx];
                it.kind   = "mnist";
                finish_item(it);
            end
        endtask
    endclass

    class random_seq extends uvm_sequence #(cnn_item);
        `uvm_object_utils(random_seq)
        int n_images = 30;
        function new(string name = "random_seq"); super.new(name); endfunction

        task body();
            cnn_item it;
            int pattern, spot;
            for (int i = 0; i < n_images; i++) begin
                it = cnn_item::type_id::create($sformatf("rand_%0d", i));
                start_item(it);
                case ($urandom_range(0, 2))
                    0: begin                                   // every pixel random
                        if (!it.randomize()) `uvm_error("RAND", "noise randomization failed")
                        it.kind = "noise";
                    end
                    1: begin                                   // mostly black, some bright strokes
                        if (!it.randomize() with {
                                foreach (pixels[j]) pixels[j] dist { 0 := 80, [1:254] := 8, 255 := 12 };
                            }) `uvm_error("RAND", "sparse randomization failed")
                        it.kind = "sparse";
                    end
                    default: begin                             // hand-made corner cases
                        pattern = $urandom_range(0, 3);
                        spot    = $urandom_range(0, 783);
                        if (!it.randomize(gap_pct)) `uvm_error("RAND", "gap randomization failed")
                        for (int p = 0; p < 784; p++)
                            case (pattern)
                                0: it.pixels[p] = 8'd0;                                  // all black
                                1: it.pixels[p] = 8'd255;                                // all white
                                2: it.pixels[p] = (((p / 28) + (p % 28)) % 2) ? 8'd255 : 8'd0; // checkerboard
                                default: it.pixels[p] = (p == spot) ? 8'd255 : 8'd0;     // one bright pixel
                            endcase
                        it.kind = $sformatf("corner%0d", pattern);
                    end
                endcase
                finish_item(it);
            end
        endtask
    endclass

    // =====================================================================
    // Driver
    // =====================================================================
    class cnn_driver extends uvm_driver #(cnn_item);
        `uvm_component_utils(cnn_driver)
        virtual cnn_if vif;
        uvm_analysis_port #(cnn_item) sent_ap;     // tells the scoreboard what we sent (with label)

        function new(string name, uvm_component parent); super.new(name, parent); endfunction

        function void build_phase(uvm_phase phase);
            super.build_phase(phase);
            if (!uvm_config_db #(virtual cnn_if)::get(this, "", "vif", vif))
                `uvm_fatal("NOVIF", "driver has no virtual interface")
            sent_ap = new("sent_ap", this);
        endfunction

        task run_phase(uvm_phase phase);
            // reset for a few cycles, then release
            vif.drv_cb.rst     <= 1'b1;
            vif.drv_cb.s_valid <= 1'b0;
            repeat (5) @(vif.drv_cb);
            vif.drv_cb.rst <= 1'b0;
            forever begin
                seq_item_port.get_next_item(req);
                drive_image(req);
                sent_ap.write(req);
                seq_item_port.item_done();
            end
        endtask

        // Offer pixels one at a time. A pixel counts as sent only if s_valid was
        // high AND s_ready (sampled BEFORE the edge by the clocking block) was high.
        task drive_image(cnn_item t);
            int p = 0;
            bit v;
            @(vif.drv_cb);                         // line up with a clock edge first
            while (p < 784) begin
                v = ($urandom_range(0, 99) >= t.gap_pct);
                vif.drv_cb.s_valid <= v;
                vif.drv_cb.s_data  <= t.pixels[p];
                @(vif.drv_cb);
                if (v && vif.drv_cb.s_ready) p++;
            end
            vif.drv_cb.s_valid <= 1'b0;
        endtask
    endclass

    // =====================================================================
    // Monitors
    // =====================================================================
    class cnn_in_monitor extends uvm_monitor;
        `uvm_component_utils(cnn_in_monitor)
        virtual cnn_if vif;
        uvm_analysis_port #(cnn_item) ap;

        function new(string name, uvm_component parent); super.new(name, parent); endfunction

        function void build_phase(uvm_phase phase);
            super.build_phase(phase);
            if (!uvm_config_db #(virtual cnn_if)::get(this, "", "vif", vif))
                `uvm_fatal("NOVIF", "input monitor has no virtual interface")
            ap = new("ap", this);
        endfunction

        task run_phase(uvm_phase phase);
            cnn_item t;
            int p = 0;
            forever begin
                @(vif.mon_cb);
                if (vif.mon_cb.rst) begin p = 0; continue; end
                if (vif.mon_cb.s_valid && vif.mon_cb.s_ready) begin
                    if (p == 0) t = cnn_item::type_id::create("observed");
                    t.pixels[p] = vif.mon_cb.s_data;
                    p++;
                    if (p == 784) begin
                        t.kind = "observed";
                        ap.write(t);
                        p = 0;
                    end
                end
            end
        endtask
    endclass

    class cnn_out_monitor extends uvm_monitor;
        `uvm_component_utils(cnn_out_monitor)
        virtual cnn_if vif;
        uvm_analysis_port #(cnn_result) ap;

        function new(string name, uvm_component parent); super.new(name, parent); endfunction

        function void build_phase(uvm_phase phase);
            super.build_phase(phase);
            if (!uvm_config_db #(virtual cnn_if)::get(this, "", "vif", vif))
                `uvm_fatal("NOVIF", "output monitor has no virtual interface")
            ap = new("ap", this);
        endfunction

        task run_phase(uvm_phase phase);
            cnn_result r;
            logic [10*32-1:0] s;
            int cyc = 0;
            forever begin
                @(vif.mon_cb);
                if (vif.mon_cb.rst) begin cyc = 0; continue; end
                if (vif.mon_cb.busy) cyc++;
                if (vif.mon_cb.done) begin
                    r = cnn_result::type_id::create("result");
                    r.cls = vif.mon_cb.class_o;
                    s = vif.mon_cb.scores_o;
                    for (int c = 0; c < 10; c++) r.scores[c] = $signed(s[32*c +: 32]);
                    r.cycles = cyc;
                    cyc = 0;
                    ap.write(r);
                end
            end
        endtask
    endclass

    // =====================================================================
    // Agent: everything on the input side
    // =====================================================================
    class cnn_in_agent extends uvm_agent;
        `uvm_component_utils(cnn_in_agent)
        cnn_sequencer  sqr;
        cnn_driver     drv;
        cnn_in_monitor mon;

        function new(string name, uvm_component parent); super.new(name, parent); endfunction

        function void build_phase(uvm_phase phase);
            super.build_phase(phase);
            sqr = cnn_sequencer ::type_id::create("sqr", this);
            drv = cnn_driver    ::type_id::create("drv", this);
            mon = cnn_in_monitor::type_id::create("mon", this);
        endfunction

        function void connect_phase(uvm_phase phase);
            drv.seq_item_port.connect(sqr.seq_item_export);
        endfunction
    endclass

    // =====================================================================
    // Scoreboard
    // =====================================================================
    class cnn_scoreboard extends uvm_scoreboard;
        `uvm_component_utils(cnn_scoreboard)
        uvm_tlm_analysis_fifo #(cnn_item)   sent_fifo;   // from the driver
        uvm_tlm_analysis_fifo #(cnn_item)   seen_fifo;   // from the input monitor
        uvm_tlm_analysis_fifo #(cnn_result) res_fifo;    // from the output monitor

        int n_checked = 0, n_errors = 0, n_labeled = 0, n_correct = 0;
        int min_cycles = 1 << 30, max_cycles = 0;

        function new(string name, uvm_component parent); super.new(name, parent); endfunction

        function void build_phase(uvm_phase phase);
            super.build_phase(phase);
            sent_fifo = new("sent_fifo", this);
            seen_fifo = new("seen_fifo", this);
            res_fifo  = new("res_fifo",  this);
            cnn_ref_pkg::load(WEIGHT_DIR);
        endfunction

        task run_phase(uvm_phase phase);
            cnn_item   sent, seen;
            cnn_result res;
            bit        bad;
            forever begin
                sent_fifo.get(sent);
                seen_fifo.get(seen);
                res_fifo.get(res);
                bad = 0;

                // 1. did the DUT receive exactly the pixels we sent?
                for (int p = 0; p < 784; p++)
                    if (seen.pixels[p] !== sent.pixels[p]) begin
                        bad = 1;
                        `uvm_error("LOAD", $sformatf("%s: pixel %0d sent %0d, DUT got %0d",
                                   sent.convert2string(), p, sent.pixels[p], seen.pixels[p]))
                        break;
                    end

                // 2. predict the answer with the reference model, from what the DUT received
                for (int p = 0; p < 784; p++) cnn_ref_pkg::img_in[p] = seen.pixels[p];
                cnn_ref_pkg::run();

                if (res.cls != cnn_ref_pkg::cls_out) begin
                    bad = 1;
                    `uvm_error("CLASS", $sformatf("%s: DUT class %0d, expected %0d",
                               sent.convert2string(), res.cls, cnn_ref_pkg::cls_out))
                end
                for (int c = 0; c < 10; c++)
                    if (res.scores[c] != cnn_ref_pkg::scores_out[c]) begin
                        bad = 1;
                        `uvm_error("SCORE", $sformatf("%s: score[%0d] DUT %0d, expected %0d",
                                   sent.convert2string(), c, res.scores[c], cnn_ref_pkg::scores_out[c]))
                    end

                n_checked++;
                if (bad) n_errors++;
                if (sent.label >= 0) begin
                    n_labeled++;
                    if (res.cls == sent.label) n_correct++;
                end
                if (res.cycles < min_cycles) min_cycles = res.cycles;
                if (res.cycles > max_cycles) max_cycles = res.cycles;
                if (n_checked % 100 == 0)
                    `uvm_info("SB", $sformatf("%0d images checked, %0d failed", n_checked, n_errors), UVM_LOW)
            end
        endtask

        function void report_phase(uvm_phase phase);
            `uvm_info("SB", "------------------------------------------------", UVM_NONE)
            `uvm_info("SB", $sformatf("Images checked     : %0d", n_checked), UVM_NONE)
            `uvm_info("SB", $sformatf("Images mismatched  : %0d", n_errors), UVM_NONE)
            if (n_labeled > 0)
                `uvm_info("SB", $sformatf("Accuracy (labeled) : %0d / %0d", n_correct, n_labeled), UVM_NONE)
            `uvm_info("SB", $sformatf("Busy cycles/image  : %0d .. %0d", min_cycles, max_cycles), UVM_NONE)
            if (n_checked > 0 && n_errors == 0)
                `uvm_info("SB", "RESULT: PASS - every image matches the reference model", UVM_NONE)
            else
                `uvm_error("SB", "RESULT: FAIL")
            `uvm_info("SB", "------------------------------------------------", UVM_NONE)
        endfunction
    endclass

    // =====================================================================
    // Environment
    // =====================================================================
    class cnn_env extends uvm_env;
        `uvm_component_utils(cnn_env)
        cnn_in_agent    agent;
        cnn_out_monitor omon;
        cnn_scoreboard  sb;

        function new(string name, uvm_component parent); super.new(name, parent); endfunction

        function void build_phase(uvm_phase phase);
            super.build_phase(phase);
            agent = cnn_in_agent   ::type_id::create("agent", this);
            omon  = cnn_out_monitor::type_id::create("omon",  this);
            sb    = cnn_scoreboard ::type_id::create("sb",    this);
        endfunction

        function void connect_phase(uvm_phase phase);
            agent.drv.sent_ap.connect(sb.sent_fifo.analysis_export);
            agent.mon.ap.connect     (sb.seen_fifo.analysis_export);
            omon.ap.connect          (sb.res_fifo.analysis_export);
        endfunction
    endclass

    // =====================================================================
    // Tests
    // =====================================================================
    class cnn_base_test extends uvm_test;
        `uvm_component_utils(cnn_base_test)
        cnn_env env;
        int     n;                               // +N=<images>

        function new(string name, uvm_component parent); super.new(name, parent); endfunction

        function void build_phase(uvm_phase phase);
            super.build_phase(phase);
            env = cnn_env::type_id::create("env", this);
            if (!$value$plusargs("N=%d", n)) n = default_n();
        endfunction

        virtual function int default_n(); return 50; endfunction

        function void end_of_elaboration_phase(uvm_phase phase);
            uvm_top.print_topology();
        endfunction

        // Wait until the scoreboard has checked `total` images, checking every
        // 10 us of sim time. One image takes ~0.45 ms, so allow 1 ms per image.
        task wait_for_results(int total);
            int waited_us = 0;
            while (env.sb.n_checked < total) begin
                #10us;
                waited_us += 10;
                if (waited_us > total * 1000)
                    `uvm_fatal("TIMEOUT", $sformatf("only %0d of %0d results after %0d us",
                               env.sb.n_checked, total, waited_us))
            end
        endtask
    endclass

    class mnist_test extends cnn_base_test;
        `uvm_component_utils(mnist_test)
        function new(string name, uvm_component parent); super.new(name, parent); endfunction
        virtual function int default_n(); return 100; endfunction

        task run_phase(uvm_phase phase);
            mnist_seq seq = mnist_seq::type_id::create("seq");
            phase.raise_objection(this);
            seq.n_images = n;
            seq.start(env.agent.sqr);
            wait_for_results(n);
            phase.drop_objection(this);
        endtask
    endclass

    class random_test extends cnn_base_test;
        `uvm_component_utils(random_test)
        function new(string name, uvm_component parent); super.new(name, parent); endfunction
        virtual function int default_n(); return 30; endfunction

        task run_phase(uvm_phase phase);
            random_seq seq = random_seq::type_id::create("seq");
            phase.raise_objection(this);
            seq.n_images = n;
            seq.start(env.agent.sqr);
            wait_for_results(n);
            phase.drop_objection(this);
        endtask
    endclass

    class full_test extends cnn_base_test;        // MNIST then random, back to back
        `uvm_component_utils(full_test)
        function new(string name, uvm_component parent); super.new(name, parent); endfunction
        virtual function int default_n(); return 100; endfunction

        task run_phase(uvm_phase phase);
            mnist_seq  s1 = mnist_seq ::type_id::create("s1");
            random_seq s2 = random_seq::type_id::create("s2");
            phase.raise_objection(this);
            s1.n_images = n;
            s2.n_images = n / 4;
            s1.start(env.agent.sqr);
            s2.start(env.agent.sqr);
            wait_for_results(n + n / 4);
            phase.drop_objection(this);
        endtask
    endclass

endpackage
