# cnn-fpga-accel

An int8 LeNet-5 handwritten-digit accelerator written from scratch in SystemVerilog
for the Digilent Nexys A7-100T, verified bit-exact against a Python reference model
with a UVM testbench.

## Status

- [x] Phase 0 — setup, spec, verification plan
- [x] Phase 1 — train LeNet-5 (float)
- [x] Phase 2 — quantize + bit-exact golden model
- [x] Phase 3 — microarchitecture on paper
- [x] Phase 4 — RTL + unit tests
  - [x] `mac_lane` + `requant` (718 cases pass)
  - [x] feature-map buffers + weight/bias ROMs (every weight and bias checked)
  - [x] pool unit (15 passes, write-monitored)
  - [x] `mac_engine`: address generator + 8 lanes + requantize + write-back (25 layer runs)
  - [x] controller + argmax + image loader = `cnn_top` (1,004 images bit-exact)
- [x] Phase 5 — UVM testbench + regression
  - [x] 5a: UVM env (agent, driver, monitors, scoreboard with SV reference model), 7 SVA assertions, MNIST + random sequences: 1,250 images, 0 mismatches
  - [x] 5b: functional coverage, mid-inference resets, 10× faster runs, multi-seed regression: 7/7 runs, 1,713 images, 99% coverage
- [x] Phase 6 — board integration (UART, display, PC app)
  - [x] `uart_rx`, `uart_tx`, `board_top` (7-seg, LEDs, timeout resync), Nexys A7 pin constraints
  - [x] simulated end to end over UART (`tb_board`), PC drawing app + hardware test script
  - [x] on the real board: 200 / 200 images bit-exact vs. the golden model, 99.0% accuracy
- [x] Phase 7 — Vivado build + timing closure: 100 MHz met (WNS +0.66 ns), 19.5 BRAM, 9 DSP
- [ ] Phase 8 — measurements + write-up

## Results so far

| Model | MNIST test accuracy (10,000 images) |
|---|---|
| Float (PyTorch, 10 epochs, Adam) | 98.87% |
| Int8 golden model (integer-only) | 98.89% |
| RTL (`cnn_top` in xsim, first 1,000 test images) | 98.2% (982 / 1000), bit-exact with the golden model on all 1,004 images |
| **FPGA (Nexys A7-100T @ 100 MHz, first 200 test images)** | **99.0% (198 / 200), bit-exact with the golden model on 200 / 200** |

- Quantization loss: **−0.02 points** (int8 matches float on 99.92% of images)
- Parameters: **44,426** (≈ 44 KB at 8 bits)
- Work per image: **≈ 282,000 multiply-accumulates**
- Largest accumulator seen on real images: **18 bits** (hardware uses 32)

## Architecture (Phase 3)

One shared engine runs every layer: an **8-lane MAC array** (one DSP each) fed by
two ping-pong feature-map buffers and a packed weight ROM, driven by a 7-step
layer table. Pooling is a separate pass; argmax picks the class from fc3's scores.

| | This design (measured, Vivado 2025.2) | Reference repo |
|---|---|---|
| BRAM36 | **19.5** | 124.5 |
| DSP | **9** (8 MAC lanes + 1 address multiply) | 166 |
| LUTs / FFs | 1,294 / 1,668 | — |
| Clock | 100 MHz, WNS +0.66 ns | 100 MHz |
| Latency | 43,481 cycles per image (0.43 ms), measured end to end | — |

Details: `docs/design_spec.md` sections 5–7. Estimates: `python python\perf_model.py`.

## Verification so far

| Block | Test | Cases | Result |
|---|---|---|---|
| `mac_lane` + `requant` | `tb/unit/tb_mac_requant.sv` | 18 directed + 500 random + 200 from the real network | PASS |
| `rom_sync`, `ram_sdp` | `tb/unit/tb_memories.sv` | read latency, all 44,426 weights + biases vs. plain per-layer files, 4096-word RAM fill/readback, simultaneous read/write | PASS |
| `mac_engine` | `tb/unit/tb_mac_engine.sv` | all 5 MAC layers × 5 images with the real weight/bias ROMs vs. golden model (incl. fc3 int32 scores); write monitor (each output address exactly once); no stray writes; exact cycle count | PASS |
| `cnn_top` (whole accelerator) | `tb/unit/tb_cnn_top.sv` | 1,000 MNIST + 4 corner-case images streamed in with random `s_valid` gaps; every class and all 10 scores vs. golden model; reset in the middle of an inference; protocol monitors (`s_ready` low while busy, 1-cycle `done`, results change only on `done`, `dbg_step` in order); timeouts on every wait | PASS (1,004 / 1,004) |
| SV reference model | `tb/unit/tb_ref_model.sv` | `cnn_ref_pkg` (plain-loop int8 LeNet-5 in SystemVerilog) vs. Python golden model on all 1,004 images | PASS |
| **UVM** (`cnn_top`) | `tb/uvm/` `full_test` | 1,000 MNIST + 250 constrained-random images (noise, sparse strokes, corner cases), random `s_valid` gaps; scoreboard checks received pixels, class and all 10 scores vs. the SV reference model; 7 SVA protocol assertions always on | PASS (1,250 / 1,250, 0 UVM errors) |
| `uart_rx`, `uart_tx` | `tb/unit/tb_uart.sv` | all 256 byte values at exact, +3% and -3% baud; bad stop bit -> framing error; glitch ignored; 200-byte TX->RX loopback | PASS |
| `board_top` (whole board) | `tb/unit/tb_board.sv` | testbench plays the PC over serial: 5 images -> 42-byte reply (class + scores) vs golden model, 7-seg and LEDs; image cut off mid-way -> timeout resync; bytes sent while busy dropped and flagged | PASS |
| `pool2x2` | `tb/unit/tb_pool.sv` | 10 real passes (pool1/pool2 vs. golden model) + 5 random shapes; write monitor (exactly one write per output, in order); no stray writes; exact cycle count (4 × outputs + 2) | PASS |

Mutation checks (each makes its test FAIL, so the tests really catch these bugs):
- treating the uint8 activation as signed, or dropping the rounding constant
- a ROM with no read register (data one cycle too early)
- an off-by-one layer base address in the weight ROM
- pool unit ignoring the read latency (`ph` instead of `ph_d`)
- pool unit writing on every read (only caught after adding the write monitor:
  the final memory contents were still correct)
- MAC engine: `first` flag not delayed to match the memory latency; kernel row/column
  swapped in the input address; output address missing the channel stride

Testbench bug found along the way: the first `tb_cnn_top` checked the valid/ready
handshake AFTER the clock edge, so it missed the 784th pixel being accepted and
hung. Fixed by sampling `s_valid && s_ready` before the edge (like the hardware),
and every wait now has a timeout.

## UVM regression (Phase 5)

`python scripts\regression.py` compiles the UVM testbench once and runs every test
with several seeds. Latest full run:

| Test | Seed | Images checked | Reset mid-image | Mismatches | Accuracy | Coverage | Reset coverage | UVM errors | SVA failures | Result |
|---|---|---|---|---|---|---|---|---|---|---|
| mnist_test | 1 | 200 | 0 | 0 | 198/200 | 78.4% | — | 0 | 0 | PASS |
| random_test | 1 | 100 | 0 | 0 | — | 62.1% | — | 0 | 0 | PASS |
| random_test | 2 | 100 | 0 | 0 | — | 64.6% | — | 0 | 0 | PASS |
| reset_test | 1 | 38 | 22 | 0 | 38/38 | 56.9% | 87.5% | 0 | 0 | PASS |
| reset_test | 2 | 41 | 19 | 0 | 41/41 | 55.4% | 100% | 0 | 0 | PASS |
| reset_test | 3 | 33 | 27 | 0 | 33/33 | 55.4% | 100% | 0 | 0 | PASS |
| full_test | 1 | 1201 | 49 | 0 | 933/951 | 99.0% | 100% | 0 | 0 | PASS |

**7 / 7 runs pass: 1,713 images bit-exact, 117 mid-image resets, 12 min 40 s total.**

What the testbench does:
- **Agent** (sequencer, driver, input monitor) drives the valid/ready pixel stream
  through clocking blocks (inputs sampled before the edge), with constrained-random
  `s_valid` gaps and resets aimed at any layer step or the pixel load
- **Scoreboard** checks the pixels the DUT received, then the class and all 10 scores
  against `cnn_ref_pkg`, an independent plain-loop SystemVerilog model of the int8
  network (itself checked against the Python golden model on 1,004 images); images
  interrupted by reset are expected to produce no result
- **Functional coverage**: predicted digit, image kind (MNIST, noise, sparse,
  black, white, checkerboard, single dot), gap level, digit × gap cross, right/wrong
  prediction, and where each reset landed (7 steps + loading)
- **7 SVA assertions** in the interface (ready/busy, one-cycle `done`, results only
  change on `done` or reset, no X, ranges), reported through UVM so any failure
  fails the test

Lessons recorded along the way:
- Making 784 pixels `rand` made xsim's solver ~10× slower and grew memory to 2.4 GB;
  only the small knobs are `rand` now, pixels come from `$urandom` loops
- An assertion caught a gap in the spec: reset also clears `class_o`/`scores_o`;
  the spec and the assertion now both say so
- SVA failures reported with `$error` don't count in UVM's summary; they now use
  `` `uvm_error ``

## FPGA build (Phase 7)

`scripts\build.bat` runs Vivado in batch mode (`scripts/build.tcl`): project creation,
synthesis, place and route, bitstream, reports. `scripts\program.bat` loads it over USB.

| Resource (xc7a100t) | Used | Available | Util |
|---|---|---|---|
| Slice LUTs | 1,294 | 63,400 | 2.0% |
| Slice registers | 1,668 | 126,800 | 1.3% |
| Block RAM tiles | 19.5 | 135 | 14.4% |
| DSPs | 9 | 240 | 3.8% |

Where the BRAM goes: weight ROM 16 (5,653 × 64 bits; Vivado stacks it 8 wide × 2 deep),
feature-map buffers 2, bias ROM 1.5.

**Timing closure story.** The first build missed 100 MHz by 2.8 ns: the critical path
was the engine's input address `c*HWIN + (y+ky)*WIN + (x+kx)`, two chained DSP
multipliers plus an adder feeding a BRAM address (12.0 ns). Because the loops walk
memory in a fixed pattern, the addresses were rewritten as running sums (+1, +row
step, +channel step; the pool unit uses a block pointer with +2 / +W+2), a classic
strength reduction. Every unit test still matched with identical cycle counts, and
the rebuild met timing with +0.66 ns of slack. Putting the MAC lanes on DSPs
(`use_dsp`) also cut LUTs from 2,352 to 1,294. The worst path is now BRAM output ->
buffer select -> DSP input (5.1 ns, 1 logic level).

**Hardware test** (`python/board_test.py`): 200 MNIST test images sent over the
USB-UART; every reply's class and all 10 scores matched the golden model
(200 / 200), 99.0% accuracy, 80 ms per image (almost all of it the 115,200-baud
link; the accelerator itself takes 0.43 ms).

## Running on the board (every power-up)

The FPGA forgets its design when it loses power, so load the bitstream each time
you switch the board on. No rebuild needed (the bitstream stays on the PC).

1. Plug the Nexys A7 into the PC with the micro-USB port labeled **PROG/UART** and
   turn the **power switch** on.
2. Open Command Prompt and load the bitstream:
   ```
   cd %USERPROFILE%\projects\cnn-fpga-accel
   scripts\program.bat
   ```
   It should end with `Programmed xc7a100t_0 with ...board_top.bit`.
3. Check the board: the rightmost 7-segment digit shows `-` and LED15 blinks.
4. Activate the Python environment:
   ```
   .venv\Scripts\activate
   ```
5. Run the drawing app, or the hardware test:
   ```
   python python\draw_app.py
   python python\board_test.py --n 200
   ```
   If the COM port isn't found, check **Device Manager -> Ports (COM & LPT) ->
   USB Serial Port (COMx)** and add `--port COMx`.

If the build files are missing (fresh clone), run `scripts\build.bat` once first
(~10 min). If the PC reports "is the bitstream loaded?", the board was power-cycled
or unplugged: repeat step 2.

## Using the board (Phase 6)

- **Protocol** (USB-UART, 115200 baud, 8N1): the PC sends the 784 pixels of a 28x28
  image row by row; the board replies with 42 bytes: `0xA5`, the class, then the 10
  scores as 4-byte little-endian signed integers.
- **Display**: the predicted digit on the rightmost 7-segment digit (`-` until the
  first result); the decimal point is lit while computing.
- **LEDs**: LED0 busy, LED1 result ready, LED2 UART framing error, LED3 byte dropped
  while busy, LED4 timeout resync, LED11-8 class in binary, LED15 heartbeat.
  CPU_RESET clears everything.
- **Self-healing framing**: if an image stops part-way, the board resets the
  accelerator after 20 ms of silence, so the next image starts at pixel 0.
- **PC side**: `python/draw_app.py` (draw a digit with the mouse; shows the 28x28
  image sent, the answer, all 10 scores, and whether the board's scores match the
  golden model exactly) and `python/board_test.py` (sends MNIST test images and
  checks every reply bit-exact against the golden model).

## Number format (details in `docs/design_spec.md`)

- Activations **uint8** (0–255), weights **int8**, biases and accumulators **int32**
- All scales are powers of two, so rescaling is a shift:
  `out = clamp((acc + 2^(s-1)) >> s, 0, 255)`  (the clamp is also the ReLU)

| Layer | Weight frac bits | In frac bits | Out frac bits | Shift |
|---|---|---|---|---|
| conv1 | 7 | 8 | 6 | 9 |
| conv2 | 7 | 6 | 5 | 8 |
| fc1 | 7 | 5 | 3 | 9 |
| fc2 | 7 | 3 | 3 | 7 |
| fc3 | 8 | 3 | — (raw int32 scores) | — |

## How to reproduce

Windows, from the repo root, with the venv active (`.venv\Scripts\activate`):

```
python python\train.py               # train LeNet-5 -> python\lenet5_float.pt
python python\export_weights.py      # -> weights_float.npz, data\mnist_uint8.npz
python python\quantize.py            # -> weights_int.npz, quant_params.json
python python\golden_model.py --selftest
python python\export_mem.py          # -> mem\weights\*.mem (incl. packed weights_p8.mem),
                                     #    mem\vectors\*, rtl\cnn_params_pkg.sv
python python\perf_model.py          # cycle / BRAM / DSP estimates for P = 1..16
scripts\run_uvm_smoke.bat            # check UVM works in xsim
python python\gen_unit_vectors.py    # -> mem\unit\mac_requant_vectors.txt
scripts\run_unit.bat tb_mac_requant  # unit test: MAC lane + requantize
scripts\run_unit.bat tb_memories     # unit test: weight/bias ROMs + feature-map RAM
scripts\run_unit.bat tb_pool         # unit test: 2x2 max-pool pass
scripts\run_unit.bat tb_mac_engine   # unit test: one conv/fc layer at a time (takes a minute)
scripts\run_unit.bat tb_cnn_top "N=1004"   # whole accelerator, all exported images (~4 min)
scripts\run_unit.bat tb_ref_model "N=1004" # SV reference model vs. Python golden model
scripts\run_uvm.bat mnist_test 20          # UVM: 20 MNIST images (tests: mnist_test, random_test, full_test)
scripts\run_uvm.bat full_test 1000 1       # UVM: 1,000 MNIST + 250 random images, seed 1
scripts\run_uvm.bat reset_test 60 2        # UVM: 60 MNIST images, ~40% reset mid-image
python scripts\regression.py               # every UVM test x several seeds, summary table (~13 min)
python scripts\regression.py --quick       # same with 1/5 the images (~3 min)
scripts\run_unit.bat tb_uart               # unit test: UART receiver + transmitter
scripts\run_unit.bat tb_board              # whole board over a simulated serial line
python python\draw_app.py --sim            # drawing app without a board (golden model)
python python\draw_app.py                  # drawing app talking to the board
python python\board_test.py --n 1000       # real board vs golden model, bit-exact
scripts\build.bat                          # Vivado: synth + impl + bitstream + reports (~10 min)
scripts\program.bat                        # load the bitstream onto the board
```

## Folder layout

| Folder | What goes in it |
|---|---|
| `docs/` | Design spec and verification plan |
| `python/` | Training, quantization, golden model, test-vector export, PC drawing app |
| `rtl/` | Synthesizable SystemVerilog (the hardware) |
| `tb/unit/` | Small self-checking testbenches, one per RTL block |
| `tb/uvm/` | UVM testbench for the full accelerator |
| `mem/` | Generated `.mem` files (weights committed; test vectors regenerated) |
| `constraints/` | Nexys A7 pin constraints (`.xdc`) |
| `scripts/` | Helper scripts (tool check, sim runs, regression, Vivado build) |

## Tools

Vivado 2025.2 (synthesis + xsim with UVM 1.2), Python 3 with PyTorch (CPU) and numpy.
