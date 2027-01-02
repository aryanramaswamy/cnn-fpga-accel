# cnn-fpga-accel

A handwritten-digit recognizer running on an FPGA. I trained LeNet-5 on MNIST,
quantized it to 8-bit integers, and wrote the accelerator from scratch in
SystemVerilog for a Digilent Nexys A7-100T. It's verified bit-exact against a Python
golden model with unit tests, a UVM testbench and on the real board.

![Demo: drawing digits on the PC, the board shows the answer](docs/images/demo.gif)

*Drawing digits in the PC app. The board computes the answer and shows it on the
7-segment display; the app shows the same digit, all 10 scores, and confirms the
board's scores exactly match the golden model.*

## Results

| | |
|---|---|
| **Accuracy** (MNIST test set) | 98.87% float, 98.89% int8 (all 10,000 images); **98.2% on the FPGA** (first 1,000 images, identical to the golden model) |
| **Correctness** | bit-exact (class and all 10 scores) with the golden model in every test, and on **1,000 / 1,000** images on the real board |
| **Resources** | **19.5 BRAM, 9 DSP**, 1,294 LUTs (reference LeNet-5 design: 124.5 BRAM, 166 DSP) |
| **Speed** | 100 MHz, **43,481 cycles (0.43 ms) per image** |
| **Verification** | 8 self-checking testbenches; UVM regression of 7 runs, 1,713 images, 117 mid-inference resets, 99% functional coverage, 7 SVA assertions |

## How it works

![Block diagram](docs/images/block_diagram.png)

- **int8 quantization.** 8-bit weights and activations, 32-bit accumulators, and
  power-of-two scales, so rescaling is a shift with rounding and a clamp (which is
  also the ReLU). No accuracy loss vs. float.
- **One shared engine.** Instead of separate hardware per layer, one 8-lane MAC array
  runs all five conv/fc layers. Each lane computes a different output channel and all
  lanes share one input byte per cycle, so one memory read feeds all of them.
- **Packed weights.** The weight ROM stores the 8 lanes' weights side by side in
  64-bit words, so one read gives every lane its weight.
- **Ping-pong buffers.** Each layer reads one feature-map RAM and writes the other; a
  7-step controller walks conv1, pool1, conv2, pool2, fc1, fc2, fc3, then argmax.
- **3-stage pipeline** (issue addresses, MAC, capture), with write-back overlapped
  with the next group's MACs.

Full details: [`docs/design_spec.md`](docs/design_spec.md).

## Verification

- **Golden model**: integer-only Python model of exactly the hardware's math, checked
  against slow plain loops. A second, independent model in SystemVerilog
  (`cnn_ref_pkg`) is checked against it on 1,004 images and feeds the UVM scoreboard.
- **Unit tests** for every block, each compared to the golden model, with write
  monitors and exact cycle counts. Planted bugs (wrong signedness, missed memory
  latency, swapped address terms, ...) make them fail.
- **UVM**: agent with clocking blocks, constrained-random stimulus (MNIST, noise,
  corner cases, random `s_valid` gaps, resets aimed at any layer), scoreboard,
  functional coverage, SVA assertions, multi-seed regression script.

Full tables, the regression run and the planted-bug list: [`docs/verification.md`](docs/verification.md).

## FPGA build

| Resource (xc7a100t) | Used | Util |
|---|---|---|
| Slice LUTs | 1,294 | 2.0% |
| Slice registers | 1,668 | 1.3% |
| Block RAM tiles | 19.5 | 14.4% |
| DSPs | 9 | 3.8% |

100 MHz met with +0.66 ns of slack. The first build missed by 2.8 ns because of
multiplier-based address math; rewriting the addresses as running sums fixed it with
identical cycle counts. Details: [`docs/fpga_build.md`](docs/fpga_build.md).

## Running on the board (every power-up)

The FPGA forgets its design when it loses power, so load the bitstream each time you
switch the board on. No rebuild needed (the bitstream stays on the PC).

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
(~10 min). If the PC reports "is the bitstream loaded?", the board was power-cycled or
unplugged: repeat step 2.

## Reproduce from scratch

Windows, from the repo root, with the venv active. Tools: Vivado 2025.2 (synthesis,
and xsim with UVM 1.2), Python 3 with PyTorch (CPU), numpy, pyserial, Pillow.

```
:: 1. model
python python\train.py                     # train LeNet-5 (float)
python python\export_weights.py            # weights + MNIST to numpy
python python\quantize.py                  # int8 weights, shifts, accuracy report
python python\golden_model.py --selftest   # check the golden model
python python\export_mem.py                # .mem files, test vectors, rtl\cnn_params_pkg.sv

:: 2. unit tests
python python\gen_unit_vectors.py
scripts\run_unit.bat tb_mac_requant
scripts\run_unit.bat tb_memories
scripts\run_unit.bat tb_pool
scripts\run_unit.bat tb_mac_engine
scripts\run_unit.bat tb_cnn_top "N=1004"
scripts\run_unit.bat tb_ref_model "N=1004"
scripts\run_unit.bat tb_uart
scripts\run_unit.bat tb_board

:: 3. UVM
scripts\run_uvm.bat mnist_test 20          # also: random_test, reset_test, full_test
python scripts\regression.py               # all tests x seeds (~13 min), --quick (~3 min)

:: 4. hardware
scripts\build.bat                          # synth + impl + bitstream + reports (~10 min)
scripts\program.bat
python python\board_test.py --n 1000
python python\draw_app.py                  # or --sim to run without a board
```

## Repo layout

| Folder | Contents |
|---|---|
| `rtl/` | `mac_lane`, `requant`, `rom_sync`, `ram_sdp`, `pool2x2`, `mac_engine`, `cnn_top`, `uart_rx`, `uart_tx`, `board_top`, generated `cnn_params_pkg` |
| `tb/unit/` | self-checking testbench per block, plus whole-accelerator and whole-board tests |
| `tb/uvm/` | interface with SVA, UVM package (sequences, agent, scoreboard, coverage, tests), SV reference model |
| `python/` | training, quantization, golden model, `.mem` export, performance model, drawing app, board test |
| `mem/` | weight/bias `.mem` files (test vectors are regenerated) |
| `constraints/` | Nexys A7-100T pin constraints |
| `scripts/` | unit/UVM run scripts, regression, Vivado build and program |
| `docs/` | design spec, verification, FPGA build notes, images |
