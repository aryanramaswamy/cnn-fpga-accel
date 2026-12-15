# Design Spec — int8 LeNet-5 Accelerator

Status: DRAFT. Fill in each "TBD" as the matching phase is finished.

## 1. Goal
Classify a 28×28 grayscale handwritten digit (0–9) on a Nexys A7-100T.
The result must match the Python golden model bit for bit.

## 2. Target
| Item | Value |
|---|---|
| Board | Digilent Nexys A7-100T |
| FPGA part | xc7a100tcsg324-1 |
| Clock | 100 MHz board oscillator (pin E3) |
| Reset | CPU_RESETN button (active low), synchronized inside the design |

## 3. Network (LeNet-5)
| Layer | Input | Output | Notes |
|---|---|---|---|
| conv1 | 1×28×28 | 6×24×24 | 5×5 kernel, stride 1, no padding, ReLU |
| pool1 | 6×24×24 | 6×12×12 | 2×2 max, stride 2 |
| conv2 | 6×12×12 | 16×8×8 | 5×5 kernel, stride 1, no padding, ReLU |
| pool2 | 16×8×8 | 16×4×4 | 2×2 max, stride 2 |
| fc1 | 256 | 120 | ReLU |
| fc2 | 120 | 84 | ReLU |
| fc3 | 84 | 10 | no activation; argmax → class |

## 4. Number format  (decided in Phase 2)
- Weights: int8 signed — TBD details
- Activations: int8 — TBD signed/unsigned
- Accumulator width: TBD bits
- Per-layer shift amounts: TBD
- Rounding rule: TBD
- Saturation rule: TBD

## 5. Memory layout  (decided in Phase 2/3)
- Weight order in `.mem` files: TBD
- Feature-map buffer layout: TBD

## 6. Microarchitecture  (decided in Phase 3)
- Number of parallel MACs (P): parameter, default TBD
- Block diagram: TBD

## 7. `cnn_top` interface  (decided in Phase 3)
| Signal | Dir | Width | Meaning |
|---|---|---|---|
| clk | in | 1 | 100 MHz clock |
| rst | in | 1 | synchronous reset, active high |
| TBD | | | |

## 8. Targets
| Metric | Target |
|---|---|
| RTL vs golden model match | 100% of test images |
| Accuracy (int8) | ≥ 98% on MNIST test set |
| Timing | WNS ≥ 0 at 100 MHz |
| BRAM | far below the reference design's 124.5 BRAM36 |
