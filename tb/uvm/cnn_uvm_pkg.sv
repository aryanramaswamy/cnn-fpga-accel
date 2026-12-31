// cnn_uvm_pkg.sv
// All UVM classes for verifying cnn_top.
//
//   cnn_item         one image to send: pixels + random "knobs" (s_valid gaps,
//                    whether and where to reset in the middle)
//   cnn_result       one answer from the DUT (class + 10 scores + cycles)
//   mnist_seq        real MNIST test images from mem/vectors/ (optional resets)
//   random_seq       generated images: noise, sparse strokes, corner cases
//   cnn_driver       drives the pixel stream through the valid/ready handshake,
//                    and pulls reset in the middle of an image when asked
//   cnn_in_monitor   records the pixels the DUT actually ACCEPTED
//   cnn_out_monitor  records every result (on done) + where resets landed
//   cnn_in_agent     sequencer + driver + input monitor
//   cnn_scoreboard   predicts each answer with cnn_ref_pkg, compares, and
//                    collects functional coverage
//   cnn_env          agent + output monitor + scoreboard
//   tests            mnist_test, random_test, reset_test, full_test
//
// Data flow:   sequence -> sequencer -> driver -> DUT -> monitors -> scoreboard
//                                         \___ "what was sent" ___/
//
// PERFORMANCE NOTE: pixels are NOT `rand`. Only the small knobs are solved by
// the constraint solver; the 784 pixels are filled with $urandom loops. Making
// 784 bytes `rand` made every randomize() call slow and memory-hungry in xsim.

`timescale 1ns/1ps

package cnn_uvm_pkg;
    import uvm_pkg::*;
    `include "uvm_macros.svh"

    localparam string WEIGHT_DIR = "../../../mem/weights/";   // sim runs in build/uvm/sim/
    localparam string VEC_DIR    = "../../../mem/vectors/";

    // MNIST images + labels, loaded once by mnist_seq (package level)
    localparam int MNIST_MAX = 1000;     // real MNIST images in images.mem (4 corner cases follow)
    logic [7:0] mnist_imgs   [0:MNIST_MAX*784-1];
    int         mnist_labels [0:MNIST_MAX-1];
    bit         mnist_loaded = 0;

    // Image kinds (used by sequences, scoreboard and coverage)
    localparam int K_MNIST = 0, K_NOISE = 1, K_SPARSE = 2,
                   K_BLACK = 3, K_WHITE = 4, K_CHECKER = 5, K_DOT = 6;
    localparam int RESET_WHILE_LOADING = 7;   // reset_step value meaning "during the pixel load"

    function automatic string kind_name(int k);
        case (k)
            K_MNIST:   return "mnist";
            K_NOISE:   return "noise";
            K_SPARSE:  return "sparse";
            K_BLACK:   return "all-black";
            K_WHITE:   return "all-white";
            K_CHECKER: return "checkerboard";
            default:   return "single-dot";
        endcase
    endfunction

    // =====================================================================
    // Transactions
    // =====================================================================
    class cnn_item extends uvm_sequence_item;
        bit [7:0]          pixels [784];    // filled by the sequence (not rand: see note above)
        rand int unsigned  gap_pct;         // % of cycles the driver holds s_valid low
        rand int unsigned  reset_step;      // where to reset: 0..6 = layer step, 7 = while loading
        bit                do_reset = 0;    // 1 = interrupt this image with a reset
        int                img_id   = -1;   // MNIST index, -1 = generated
        int                label    = -1;   // true digit, -1 = unknown
        int                kind     = K_MNIST;

        constraint c_gap {
            gap_pct <= 60;
            gap_pct dist { 0 := 30, [1:15] := 25, [16:35] := 25, [36:60] := 20 };
        }
        constraint c_reset { reset_step <= 7; }

        `uvm_object_utils(cnn_item)
        function new(string name = "cnn_item"); super.new(name); endfunction

        function string convert2string();
            return $sformatf("%s id=%0d label=%0d gap=%0d%%%s", kind_name(kind), img_id, label, gap_pct,
                             do_reset ? $sformatf(" RESET@%0d", reset_step) : "");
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
        int n_images  = 100;
        int reset_pct = 0;                   // % of images that get a mid-image reset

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
                if (!it.randomize()) `uvm_error("RAND", "knob randomization failed")
                it.do_reset = ($urandom_range(0, 99) < reset_pct);
                for (int p = 0; p < 784; p++) it.pixels[p] = mnist_imgs[idx*784 + p];
                it.img_id = idx;
                it.label  = mnist_labels[idx];
                it.kind   = K_MNIST;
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
            int r, spot;
            for (int i = 0; i < n_images; i++) begin
                it = cnn_item::type_id::create($sformatf("rand_%0d", i));
                start_item(it);
                if (!it.randomize()) `uvm_error("RAND", "knob randomization failed")
                // choose a kind: noise 30%, sparse 40%, each corner case 7.5%
                r = $urandom_range(0, 99);
                it.kind = (r < 30) ? K_NOISE : (r < 70) ? K_SPARSE : K_BLACK + ((r - 70) / 8);
                if (it.kind > K_DOT) it.kind = K_DOT;
                spot = $urandom_range(0, 783);
                for (int p = 0; p < 784; p++)
                    case (it.kind)
                        K_NOISE:   it.pixels[p] = $urandom_range(0, 255);
                        K_SPARSE: begin                           // 80% black, 8% grey, 12% white
                            r = $urandom_range(0, 99);
                            it.pixels[p] = (r < 80) ? 8'd0 : (r < 88) ? 8'($urandom_range(1, 254)) : 8'd255;
                        end
                        K_BLACK:   it.pixels[p] = 8'd0;
                        K_WHITE:   it.pixels[p] = 8'd255;
                        K_CHECKER: it.pixels[p] = (((p / 28) + (p % 28)) % 2) ? 8'd255 : 8'd0;
                        default:   it.pixels[p] = (p == spot) ? 8'd255 : 8'd0;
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
            vif.drv_cb.s_valid <= 1'b0;
            pulse_reset(5);
            forever begin
                seq_item_port.get_next_item(req);
                drive_image(req);
                sent_ap.write(req);                // written AFTER any reset, so the
                seq_item_port.item_done();         // scoreboard knows if it was aborted
            end
        endtask

        task pulse_reset(int cycles);
            vif.drv_cb.rst <= 1'b1;
            repeat (cycles) @(vif.drv_cb);
            vif.drv_cb.rst <= 1'b0;
            @(vif.drv_cb);
        endtask

        // Offer pixels one at a time. A pixel counts as sent only if s_valid was
        // high AND s_ready (sampled BEFORE the edge by the clocking block) was high.
        task drive_image(cnn_item t);
            int p = 0, stop_at = 784, waitc = 0;
            bit v;
            if (t.do_reset && t.reset_step == RESET_WHILE_LOADING)
                stop_at = $urandom_range(1, 783);  // reset part-way through the load

            @(vif.drv_cb);                         // line up with a clock edge first
            while (p < stop_at) begin
                v = ($urandom_range(0, 99) >= t.gap_pct);
                vif.drv_cb.s_valid <= v;
                vif.drv_cb.s_data  <= t.pixels[p];
                @(vif.drv_cb);
                if (v && vif.drv_cb.s_ready) p++;
            end
            vif.drv_cb.s_valid <= 1'b0;

            if (!t.do_reset) return;

            if (t.reset_step != RESET_WHILE_LOADING) begin
                // wait until the DUT is in the chosen layer step, then a little longer
                // (every step lasts >= 172 cycles, so 0..20 extra stays inside it)
                while (!(vif.drv_cb.busy && vif.drv_cb.dbg_step == t.reset_step[2:0])) begin
                    @(vif.drv_cb);
                    if (++waitc > 100000) `uvm_fatal("DRV", $sformatf("never reached step %0d", t.reset_step))
                end
                repeat ($urandom_range(0, 20)) @(vif.drv_cb);
                if (!vif.drv_cb.busy) `uvm_error("DRV", "reset landed after the image finished")
            end
            pulse_reset($urandom_range(1, 4));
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
                if (vif.mon_cb.rst) begin p = 0; continue; end     // partial image is dropped
                if (vif.mon_cb.s_valid && vif.mon_cb.s_ready) begin
                    if (p == 0) t = cnn_item::type_id::create("observed");
                    t.pixels[p] = vif.mon_cb.s_data;
                    p++;
                    if (p == 784) begin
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

        // ---- reset coverage: where was the DUT when reset arrived? ----
        int reset_where;                           // 0..6 = layer step, 7 = not busy (loading/idle)
        covergroup cg_reset;
            cp_where: coverpoint reset_where {
                bins step[]  = {[0:6]};
                bins loading = {7};
            }
        endgroup

        function new(string name, uvm_component parent);
            super.new(name, parent);
            cg_reset = new();
        endfunction

        function void build_phase(uvm_phase phase);
            super.build_phase(phase);
            if (!uvm_config_db #(virtual cnn_if)::get(this, "", "vif", vif))
                `uvm_fatal("NOVIF", "output monitor has no virtual interface")
            ap = new("ap", this);
        endfunction

        task run_phase(uvm_phase phase);
            cnn_result r;
            logic [10*32-1:0] s;
            int  cyc = 0;
            bit  prev_rst = 1, prev_busy = 0;
            int  prev_step = 0;
            forever begin
                @(vif.mon_cb);
                if (vif.mon_cb.rst && !prev_rst) begin         // a reset just started
                    reset_where = prev_busy ? prev_step : RESET_WHILE_LOADING;
                    cg_reset.sample();
                end
                prev_rst  = vif.mon_cb.rst;
                prev_busy = vif.mon_cb.busy;
                prev_step = vif.mon_cb.dbg_step;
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

        function void report_phase(uvm_phase phase);
            `uvm_info("COV", $sformatf("Reset coverage (reset during each step + loading): %0.1f%%",
                      cg_reset.get_coverage()), UVM_NONE)
        endfunction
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
    // Scoreboard (+ functional coverage of what was checked)
    // =====================================================================
    class cnn_scoreboard extends uvm_scoreboard;
        `uvm_component_utils(cnn_scoreboard)
        uvm_tlm_analysis_fifo #(cnn_item)   sent_fifo;   // from the driver
        uvm_tlm_analysis_fifo #(cnn_item)   seen_fifo;   // from the input monitor
        uvm_tlm_analysis_fifo #(cnn_result) res_fifo;    // from the output monitor

        int n_checked = 0, n_errors = 0, n_labeled = 0, n_correct = 0, n_aborted = 0;
        int n_done    = 0;                               // checked + aborted (the test waits on this)
        int min_cycles = 1 << 30, max_cycles = 0;

        // ---- functional coverage, sampled once per checked image ----
        int cov_cls, cov_kind, cov_gap, cov_correct;
        covergroup cg_image;
            cp_class: coverpoint cov_cls { bins digit[] = {[0:9]}; }
            cp_kind:  coverpoint cov_kind {
                bins mnist = {K_MNIST}; bins noise = {K_NOISE}; bins sparse = {K_SPARSE};
                bins black = {K_BLACK}; bins white = {K_WHITE}; bins checkers = {K_CHECKER}; bins dot = {K_DOT};
            }
            cp_gap:   coverpoint cov_gap {
                bins none = {0}; bins light = {[1:15]}; bins mid = {[16:35]}; bins heavy = {[36:60]};
            }
            cp_mnist_result: coverpoint cov_correct {    // only sampled meaningfully for MNIST
                bins right = {1}; bins wrong = {0}; ignore_bins no_label = {-1};
            }
            x_class_gap: cross cp_class, cp_gap;         // every digit seen at every gap level
        endgroup

        function new(string name, uvm_component parent);
            super.new(name, parent);
            cg_image = new();
        endfunction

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

                // ---- an image interrupted by reset produces no result ----
                if (sent.do_reset) begin
                    // if the whole image was accepted before the reset, the input
                    // monitor recorded it: throw that record away too
                    if (sent.reset_step != RESET_WHILE_LOADING) seen_fifo.get(seen);
                    n_aborted++;
                    n_done++;
                    continue;
                end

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
                n_done++;
                if (bad) n_errors++;
                if (sent.label >= 0) begin
                    n_labeled++;
                    if (res.cls == sent.label) n_correct++;
                end
                if (res.cycles < min_cycles) min_cycles = res.cycles;
                if (res.cycles > max_cycles) max_cycles = res.cycles;

                cov_cls     = res.cls;
                cov_kind    = sent.kind;
                cov_gap     = sent.gap_pct;
                cov_correct = (sent.label < 0) ? -1 : (res.cls == sent.label);
                cg_image.sample();

                if (n_checked % 100 == 0)
                    `uvm_info("SB", $sformatf("%0d images checked, %0d failed", n_checked, n_errors), UVM_LOW)
            end
        endtask

        function void report_phase(uvm_phase phase);
            `uvm_info("SB", "------------------------------------------------", UVM_NONE)
            `uvm_info("SB", $sformatf("Images checked     : %0d", n_checked), UVM_NONE)
            `uvm_info("SB", $sformatf("Images mismatched  : %0d", n_errors), UVM_NONE)
            `uvm_info("SB", $sformatf("Images aborted     : %0d (reset mid-image)", n_aborted), UVM_NONE)
            if (n_labeled > 0)
                `uvm_info("SB", $sformatf("Accuracy (labeled) : %0d / %0d", n_correct, n_labeled), UVM_NONE)
            if (n_checked > 0)
                `uvm_info("SB", $sformatf("Busy cycles/image  : %0d .. %0d", min_cycles, max_cycles), UVM_NONE)
            `uvm_info("COV", $sformatf("Coverage  class %0.1f%% | kind %0.1f%% | gap %0.1f%% | class x gap %0.1f%% | overall %0.1f%%",
                      cg_image.cp_class.get_coverage(), cg_image.cp_kind.get_coverage(),
                      cg_image.cp_gap.get_coverage(), cg_image.x_class_gap.get_coverage(),
                      cg_image.get_coverage()), UVM_NONE)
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

        // Wait until the scoreboard has handled `total` images (checked or aborted),
        // checking every 10 us of sim time. One image takes ~0.45 ms; allow 1 ms each.
        task wait_for_results(int total);
            int waited_us = 0;
            while (env.sb.n_done < total) begin
                #10us;
                waited_us += 10;
                if (waited_us > total * 1000)
                    `uvm_fatal("TIMEOUT", $sformatf("only %0d of %0d images handled after %0d us",
                               env.sb.n_done, total, waited_us))
            end
        endtask
    endclass

    class mnist_test extends cnn_base_test;      // real images, no resets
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

    class random_test extends cnn_base_test;     // generated images, no resets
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

    class reset_test extends cnn_base_test;      // real images, 40% interrupted by reset
        `uvm_component_utils(reset_test)
        function new(string name, uvm_component parent); super.new(name, parent); endfunction
        virtual function int default_n(); return 60; endfunction

        task run_phase(uvm_phase phase);
            mnist_seq seq = mnist_seq::type_id::create("seq");
            phase.raise_objection(this);
            seq.n_images  = n;
            seq.reset_pct = 40;
            seq.start(env.agent.sqr);
            wait_for_results(n);
            phase.drop_objection(this);
        endtask
    endclass

    class full_test extends cnn_base_test;       // MNIST (5% resets) then random, back to back
        `uvm_component_utils(full_test)
        function new(string name, uvm_component parent); super.new(name, parent); endfunction
        virtual function int default_n(); return 100; endfunction

        task run_phase(uvm_phase phase);
            mnist_seq  s1 = mnist_seq ::type_id::create("s1");
            random_seq s2 = random_seq::type_id::create("s2");
            phase.raise_objection(this);
            s1.n_images  = n;
            s1.reset_pct = 5;
            s2.n_images  = n / 4;
            s1.start(env.agent.sqr);
            s2.start(env.agent.sqr);
            wait_for_results(n + n / 4);
            phase.drop_objection(this);
        endtask
    endclass

endpackage
