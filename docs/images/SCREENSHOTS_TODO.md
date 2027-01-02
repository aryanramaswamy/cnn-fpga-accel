# Screenshots to capture for the README

Capture these at the end of the project (Win + Shift + S), save them in this folder
with these exact names. Keep text readable; crop to the important part.

| Done | File | How to get it | What it should show |
|---|---|---|---|
| [x] | `mac_waveform.png` | xsim GUI on `tb_mac_requant`, 0–140 ns | Rounding (15→8), ReLU (−255→0), saturation (32385→255), rounding ties |
| [ ] | `unit_tests_pass.png` | Run every unit test script | The PASS line of each unit test |
| [x] | `block_diagram.png` (+ `.svg`) | Made from the Phase 3 diagram | Accelerator block diagram |
| [ ] | `memory_waveform.png` | xsim GUI on the memory unit test | ROM/RAM read: address, then data one cycle later |
| [ ] | `layer_steps_waveform.png` | xsim GUI on `cnn_top`, one whole image | `dbg_step` going 0→6, then `done` pulse with `class_o` |
| [ ] | `uvm_regression.png` | UVM regression script | Report summary: 0 errors, images checked, match rate |
| [ ] | `coverage.png` | xsim coverage report | Functional coverage % |
| [ ] | `utilization.png` | Vivado → Reports → Report Utilization | BRAM, DSP, LUT, FF used |
| [ ] | `timing.png` | Vivado → Reports → Timing Summary | WNS ≥ 0 at 100 MHz |
| [x] | `demo.gif` + `demo_still.jpg` | Phone video of the board (2x speed, cropped) | Drawing a digit and the board showing the right answer |

The unchecked ones are optional extras. The README already has the demo and the
block diagram, and the numbers for the rest are in `docs/verification.md` and
`docs/fpga_build.md`.
