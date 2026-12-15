# cnn-fpga-accel

An int8 LeNet-5 handwritten-digit accelerator written from scratch in SystemVerilog
for the Digilent Nexys A7-100T, verified bit-exact against a Python reference model
with a UVM testbench.

## Folder layout

| Folder | What goes in it |
|---|---|
| `docs/` | Design spec and verification plan |
| `python/` | Training, quantization, golden model, test-vector export, PC drawing app |
| `rtl/` | Synthesizable SystemVerilog (the hardware) |
| `tb/unit/` | Small self-checking testbenches, one per RTL block |
| `tb/uvm/` | UVM testbench for the full accelerator |
| `mem/` | Generated `.mem` files (weights, biases, test vectors) |
| `constraints/` | Nexys A7 pin constraints (`.xdc`) |
| `scripts/` | Helper scripts (tool check, sim runs, regression, Vivado build) |

## Status

- [ ] Phase 0 — setup, spec, verification plan
- [ ] Phase 1 — train LeNet-5 (float)
- [ ] Phase 2 — quantize + bit-exact golden model
- [ ] Phase 3 — microarchitecture on paper
- [ ] Phase 4 — RTL + unit tests
- [ ] Phase 5 — UVM testbench + regression
- [ ] Phase 6 — board integration (UART, display, PC app)
- [ ] Phase 7 — Vivado build + timing closure
- [ ] Phase 8 — measurements + write-up
