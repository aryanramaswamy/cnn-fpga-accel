# Verification

Everything is checked against one answer key: the integer-only Python golden model
(`python/golden_model.py`), which matches the trained float model's accuracy
(98.89% vs 98.87%). "Bit-exact" below means the class AND all 10 int32 scores match.

## Answer keys

| Model | What it is | How it's checked |
|---|---|---|
| `python/golden_model.py` | integer-only numpy model, exactly the hardware's math | `--selftest`: fast numpy version vs. slow plain loops |
| `tb/uvm/cnn_ref_pkg.sv` | the same network as plain SystemVerilog loops, no shared code with the RTL | `tb_ref_model`: matches the Python golden model on all 1,004 exported images |

## Unit and integration tests (`tb/unit/`)

| Block | Test | Cases | Result |
|---|---|---|---|
| `mac_lane` + `requant` | `tb_mac_requant.sv` | 18 directed (rounding ties, saturation, int32 extremes) + 500 random + 200 taken from the real network | PASS |
| `rom_sync`, `ram_sdp` | `tb_memories.sv` | read latency; all 44,426 weights and biases in the packed ROMs vs. the plain per-layer files; 4096-word RAM fill/readback; simultaneous read/write | PASS |
| `pool2x2` | `tb_pool.sv` | 10 real passes (pool1/pool2 vs. golden model) + 5 random shapes; write monitor (exactly one write per output, in order); no stray writes; exact cycle count (4 × outputs + 2) | PASS |
| `mac_engine` | `tb_mac_engine.sv` | all 5 MAC layers × 5 images with the real ROMs, each layer fed the golden model's input (so a failure points at one layer); write monitor; exact cycle counts | PASS |
| `cnn_top` | `tb_cnn_top.sv` | 1,000 MNIST + 4 corner-case images with random `s_valid` gaps; reset mid-inference; protocol monitors; timeouts on every wait | PASS (1,004 / 1,004) |
| `uart_rx`, `uart_tx` | `tb_uart.sv` | every byte value at exact, +3% and -3% baud; bad stop bit; glitch; 200-byte loopback | PASS |
| `board_top` | `tb_board.sv` | the testbench plays the PC over the serial line: 5 images -> 42-byte reply vs. golden model, 7-seg and LEDs; cut-off image -> timeout resync; bytes sent while busy are dropped and flagged | PASS |

Run any of them with `scripts\run_unit.bat <name>` (Windows) or `./scripts/run_unit.sh <name>`.

## UVM testbench (`tb/uvm/`)

- **Agent** (sequencer, driver, input monitor) drives the valid/ready pixel stream
  through clocking blocks, so inputs are sampled before the clock edge exactly as the
  DUT sees them. Constrained-random knobs: how often `s_valid` drops, and whether and
  where to reset (any of the 7 layer steps, or during the pixel load).
- **Sequences**: real MNIST images; noise; sparse strokes; all-black, all-white,
  checkerboard and single-dot corner cases.
- **Scoreboard**: checks that the DUT received exactly the pixels sent, then the class
  and all 10 scores against `cnn_ref_pkg`. An image interrupted by reset is expected
  to produce no result and is counted separately.
- **Functional coverage**: predicted digit, image kind, gap level, digit × gap cross,
  right/wrong prediction, and where each reset landed (7 steps + loading).
- **7 SVA assertions** in the interface: `s_ready` vs. `busy`, one-cycle `done`,
  results only change on `done` or reset, no X/Z, value ranges. Reported with
  `` `uvm_error `` so a failure fails the test.

### Regression (`python scripts\regression.py`)

| Test | Seed | Images checked | Reset mid-image | Mismatches | Accuracy | Coverage | Reset coverage | UVM errors | SVA failures | Result |
|---|---|---|---|---|---|---|---|---|---|---|
| mnist_test | 1 | 200 | 0 | 0 | 198/200 | 78.4% | n/a | 0 | 0 | PASS |
| random_test | 1 | 100 | 0 | 0 | n/a | 62.1% | n/a | 0 | 0 | PASS |
| random_test | 2 | 100 | 0 | 0 | n/a | 64.6% | n/a | 0 | 0 | PASS |
| reset_test | 1 | 38 | 22 | 0 | 38/38 | 56.9% | 87.5% | 0 | 0 | PASS |
| reset_test | 2 | 41 | 19 | 0 | 41/41 | 55.4% | 100% | 0 | 0 | PASS |
| reset_test | 3 | 33 | 27 | 0 | 33/33 | 55.4% | 100% | 0 | 0 | PASS |
| full_test | 1 | 1201 | 49 | 0 | 933/951 | 99.0% | 100% | 0 | 0 | PASS |

**7 / 7 runs pass: 1,713 images bit-exact, 117 mid-image resets, 12 min 40 s total.**
Each test targets something different, so per-run coverage varies; `full_test` mixes
everything and reaches 99%.

## Planted bugs (mutation checks)

Each of these was put into a copy of the RTL on purpose. Every one makes its test fail.

| Block | Planted bug | Caught by |
|---|---|---|
| `mac_lane` | uint8 activation treated as signed | value mismatches |
| `requant` | rounding constant dropped | value mismatches |
| `rom_sync` | no read register (data one cycle early) | latency test |
| weight ROM | off-by-one layer base address | 30,415 weight mismatches |
| `pool2x2` | read latency ignored (`ph` instead of `ph_d`) | value mismatches |
| `pool2x2` | writes on every read | **missed at first** (final memory was still right); caught after adding the write monitor |
| `mac_engine` | `first` flag not delayed to match memory latency | value mismatches |
| `mac_engine` | kernel row/column swapped in the input address | value mismatches |
| `mac_engine` | output address missing the channel stride | write monitor ("written twice") |
| `board_top` | timeout resync disabled | wrong class on the image after a cut-off one |
| ref model | one conv1 bias off by one | 10 of 300 scores (why every score is compared, not just the class) |

## Bugs and lessons found along the way

- **Handshake sampled after the clock edge** (first `tb_cnn_top`): the testbench
  missed the 784th pixel being accepted, because the DUT drops `s_ready` on that
  same edge, and hung. Fixed by sampling before the edge like the hardware; the
  UVM interface uses clocking blocks so this can't happen. Every wait now has a timeout.
- **784 `rand` pixels made the UVM testbench ~10× slower** and grew xsim to 2.4 GB.
  Only the small knobs are `rand` now; pixels come from `$urandom` loops.
- **An assertion found a gap in the spec**: reset also clears `class_o`/`scores_o`.
  The spec and the assertion now both say so.
- **SVA `$error` doesn't count in UVM's report summary**; assertions use
  `` `uvm_error `` instead.
- **Reserved words**: `before`, `checker` and `medium` are SystemVerilog keywords and
  can't be used as names.
