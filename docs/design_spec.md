# Design Spec — int8 LeNet-5 Accelerator

Status: complete through Phase 7 (built, timing met at 100 MHz, verified on hardware).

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

## 5. Memory layout  (Phase 3 — decided)

### 5.1 Packed weight ROM  (`mem/weights/weights_p8.mem`, 5653 words × 64 bits)
One read returns the weights for all P = 8 lanes. Layers are stored back to back
(conv1, conv2, fc1, fc2, fc3), each starting at its `*_W_BASE`.
```
address = W_BASE[layer] + g*K + k
word    = { w[g*P+7][k], ..., w[g*P+1][k], w[g*P+0][k] }   // lane 0 = bits [7:0]
k       = c*25 + ky*5 + kx   (conv)      k = input index   (fc)
```
Lanes past the last real output (e.g. lanes 6–7 for conv1) hold 0.

### 5.2 Packed bias ROM  (`mem/weights/biases_p8.mem`, 31 words × 256 bits)
`address = B_BASE[layer] + g`, lane 0 = bits [31:0].

### 5.3 Feature-map buffers A and B (ping-pong)
Two 4096 × 8 RAMs (1 BRAM36 each). Data stored as [channel][row][col]:
`addr = c*H*W + y*W + x`. The flattened fc input is just address 0..255.

### 5.4 Generated constants
`rtl/cnn_params_pkg.sv` is written by `python/export_mem.py` (P, ROM depths,
`*_W_BASE`, `*_B_BASE`, `*_GROUPS`, `*_K`, `*_SHIFT`). Never edit it by hand.

### 5.5 Plain per-layer files (for unit tests and debugging)
| File | Width | Order |
|---|---|---|
| `conv1_w.mem`, `conv2_w.mem` | 8 | [out_ch][in_ch][ky][kx] |
| `fc1_w.mem` … `fc3_w.mem` | 8 | [out][in] |
| `*_b.mem` | 32 | [out] |
| `vectors/images.mem` | 8 | [image][row][col], 784 lines per image |
| `vectors/expected_scores.mem` | 32 | [image][class], 10 lines per image |
| `vectors/expected_class.mem` | 4 | [image] |
| `vectors/layers/img{i}_{layer}.mem` | 8 / 32 | [ch][row][col] or [neuron] |

## 6. Microarchitecture  (Phase 3 — decided)

### 6.1 Shared engine
- One MAC array with **P = 8 lanes** (parameter). Each lane computes a DIFFERENT
  output channel (conv) or neuron (fc). All lanes get the SAME input byte each cycle.
- Lane datapath: `acc <= (first ? bias : acc) + $signed(weight) * $signed({1'b0, act})`
  (int8 × uint8, 32-bit accumulator, one DSP48 per lane).
- After the last of K inputs: requantize every lane (section 4.3) and copy all P
  results into a holding bank in one cycle. The bank is written to the destination
  buffer one value per cycle WHILE the lanes already compute the next group, so the
  write-back costs no extra time (requires K > P + 2; smallest K is 25).
- Pipeline: stage 0 issues addresses, stage 1 receives memory data and does the
  MAC, stage 2 captures finished sums. Stage-0 information (first/last, group,
  position) travels with the data as delayed copies (s1_*, s2_*).
- Implemented in `rtl/mac_engine.sv` (one layer per `start`); `rtl/pool2x2.sv`
  does the pooling passes.
- Pooling is a separate pass (4 reads → max → 1 write), not done in the MAC array.
- fc3 skips requantize; its 10 accumulators are the scores. Argmax scans them
  one per cycle (ties: lower index wins).

### 6.2 Layer table (the controller runs these 7 steps in order)
| Step | Op | Read → write | Output shape | Groups (P=8) | K | Shift |
|---|---|---|---|---|---|---|
| 0 | conv1 | A → B | 6×24×24 | 1 | 25 | 9 |
| 1 | pool1 | B → A | 6×12×12 | — | 4 | — |
| 2 | conv2 | A → B | 16×8×8 | 2 | 150 | 8 |
| 3 | pool2 | B → A | 16×4×4 | — | 4 | — |
| 4 | fc1 | A → B | 120 | 15 | 256 | 9 |
| 5 | fc2 | B → A | 84 | 11 | 120 | 7 |
| 6 | fc3 | A → scores | 10 | 2 | 84 | — |

The input image is loaded into buffer A before step 0.

### 6.3 Loop order and addresses
```
conv: for y, for x, for g:                 // output position, lane group
        for c, for ky, for kx:             // k = c*25 + ky*5 + kx
          act  = SRC[c*Hin*Win + (y+ky)*Win + (x+kx)]
          wgt  = WROM[W_BASE + g*K + k]     // P bytes, one per lane
        DST[(g*P+p)*Hout*Wout + y*Wout + x] = requant(lane p)   for each real lane p
fc:   for g: for k: act = SRC[k];  then DST[g*P+p] = requant(lane p)
pool: for c, y, x: DST[c*Ho*Wo + y*Wo + x] = max of SRC at (c, 2y+dy, 2x+dx), dy,dx in {0,1}
```

### 6.4 Estimates  (from `python/perf_model.py`)
| P | Cycles / image | Time @100 MHz | DSP | BRAM36 | Lane busy |
|---|---|---|---|---|---|
| 1 | 314,309 | 3.1 ms | 1 | 13 | 90% |
| 4 | 95,315 | 0.95 ms | 4 | 13 | 74% |
| **8** | **52,949** | **0.53 ms** | **8** | **14** | **66%** |
| 16 | 45,112 | 0.45 ms | 16 | 14 | 39% |

P = 8 chosen: going to 16 doubles the DSPs for only 15% more speed.

**Measured in unit tests (P = 8):** the MAC layers take 38,974 cycles and the two
pooling passes 4,484, about **43,500 cycles (0.44 ms)** per image, faster than the
estimate above because the write-back overlaps the next group's MACs.

| Layer | Cycles (measured) | Formula |
|---|---|---|
| conv1 | 14,410 | 576 × 1 × 25 + 4 + 6 |
| pool1 | 3,458 | 4 × 864 + 2 |
| conv2 | 19,212 | 64 × 2 × 150 + 4 + 8 |
| pool2 | 1,026 | 4 × 256 + 2 |
| fc1 | 3,852 | 15 × 256 + 4 + 8 |
| fc2 | 1,328 | 11 × 120 + 4 + 4 |
| fc3 | 172 | 2 × 84 + 4 |
Reference design: 124.5 BRAM36, 166 DSP.

## 7. `cnn_top` interface  (Phase 3 — decided)
| Signal | Dir | Width | Meaning |
|---|---|---|---|
| `clk` | in | 1 | 100 MHz clock |
| `rst` | in | 1 | synchronous reset, active high |
| `s_valid` | in | 1 | pixel stream: data is valid |
| `s_ready` | out | 1 | pixel stream: accelerator can take a pixel (low while busy) |
| `s_data` | in | 8 | pixel value 0..255, row by row, 784 per image |
| `busy` | out | 1 | high from the 784th pixel until `done` |
| `done` | out | 1 | one-cycle pulse when the result is ready |
| `class_o` | out | 4 | predicted digit 0..9, held until the next `done` |
| `scores_o` | out | 10 × 32 | fc3 scores (signed), held until the next `done` |
| `dbg_step` | out | 3 | current layer-table step (for the testbench and ILA) |

Rules: a pixel transfers on a cycle where `s_valid && s_ready`. Inference starts
automatically after the 784th pixel. Reset may arrive at any time and returns
everything to idle; it also clears `class_o` and `scores_o` to 0 (the only way
they change other than on `done`).

## 8. Targets
| Metric | Target |
|---|---|
| RTL vs golden model match | 100% of test images |
| Accuracy (int8) | ≥ 98.5% on MNIST test set (golden model: 98.89%) |
| Timing | WNS ≥ 0 at 100 MHz (met: +0.66 ns after replacing address multiplies with running sums) |
| BRAM | 19.5 BRAM36 measured (estimate was 14; weight ROM packed 8 wide × 2 deep) (reference design: 124.5) |
| DSP | 9 measured: 8 MAC lanes + 1 output-address multiply (reference design: 166) |
| Latency | 43,481 cycles ≈ 0.43 ms per image (measured end to end in `tb_cnn_top`) |
