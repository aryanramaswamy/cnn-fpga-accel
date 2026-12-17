# Design Spec — int8 LeNet-5 Accelerator

Status: Phases 0–2 filled in. Sections marked TBD are decided in later phases.

## 1. Goal
Classify a 28×28 grayscale handwritten digit (0–9) on a Nexys A7-100T.
The result must match the Python golden model (`python/golden_model.py`) bit for bit.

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
| conv2 | 6×12×12 | 16×8×8 | 5×5×6 kernel, stride 1, no padding, ReLU |
| pool2 | 16×8×8 | 16×4×4 | 2×2 max, stride 2 |
| flatten | 16×4×4 | 256 | order: channel → row → column |
| fc1 | 256 | 120 | ReLU |
| fc2 | 120 | 84 | ReLU |
| fc3 | 84 | 10 | no activation; raw int32 scores; argmax → class |

Parameters: 44,426. Work per image: ≈ 282,000 MACs.

## 4. Number format  (Phase 2 — decided)

### 4.1 Types
| Quantity | Type | Meaning |
|---|---|---|
| Activations (incl. input pixels) | uint8, 0..255 | real value = a / 2^fa |
| Weights | int8, −128..127 | real value = w / 2^fw |
| Biases | int32 | pre-scaled to 2^(fw + fa_in), added directly to the accumulator |
| Accumulator | int32 (signed) | largest seen on the test set: 18 bits |

Input pixels are read as pixel / 256 (fa = 8).

### 4.2 Per-layer constants
| Layer | fw | fa_in | fa_out | shift s = fw + fa_in − fa_out |
|---|---|---|---|---|
| conv1 | 7 | 8 | 6 | 9 |
| conv2 | 7 | 6 | 5 | 8 |
| fc1 | 7 | 5 | 3 | 9 |
| fc2 | 7 | 3 | 3 | 7 |
| fc3 | 8 | 3 | — | — (no rescale) |

Source of truth: `python/quant_params.json`. If the model is retrained, these may change.

### 4.3 Requantize rule (must be bit-exact)
For conv1, conv2, fc1, fc2:
```
acc = bias + Σ (weight × activation)         // int32, signed weight × unsigned activation
r   = (acc + (1 << (s-1))) >>> s             // round half up, ARITHMETIC shift
out = (r < 0) ? 0 : (r > 255) ? 255 : r      // clamp = saturation + ReLU
```

### 4.4 Other rules
- Max-pool runs AFTER requantize, on uint8 values.
- fc3 outputs the raw int32 accumulators as the 10 scores.
- argmax tie-break: the LOWER class index wins.

## 5. Memory layout  (Phase 2 — current; may change in Phase 3)
| File | Width | Order (last index changes fastest) |
|---|---|---|
| `mem/weights/conv1_w.mem`, `conv2_w.mem` | 8 bits | [out_ch][in_ch][ky][kx] |
| `mem/weights/fc1_w.mem` … `fc3_w.mem` | 8 bits | [out][in] |
| `mem/weights/*_b.mem` | 32 bits | [out] |
| `mem/vectors/images.mem` | 8 bits | [image][row][col], 784 lines per image |
| `mem/vectors/expected_scores.mem` | 32 bits | [image][class], 10 lines per image |
| `mem/vectors/expected_class.mem` | 4 bits | [image] |
| `mem/vectors/layers/img{i}_{layer}.mem` | 8 or 32 bits | [ch][row][col] or [neuron] |

All values are two's-complement hex, one per line (`$readmemh` format).

## 6. Microarchitecture  (Phase 3 — TBD)
- Number of parallel MACs (P): parameter, default TBD
- Block diagram: TBD

## 7. `cnn_top` interface  (Phase 3 — TBD)
| Signal | Dir | Width | Meaning |
|---|---|---|---|
| clk | in | 1 | 100 MHz clock |
| rst | in | 1 | synchronous reset, active high |
| TBD | | | |

## 8. Targets
| Metric | Target |
|---|---|
| RTL vs golden model match | 100% of test images |
| Accuracy (int8) | ≥ 98.5% on MNIST test set (golden model: 98.89%) |
| Timing | WNS ≥ 0 at 100 MHz |
| BRAM | far below the reference design's 124.5 BRAM36 |
