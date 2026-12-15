# Verification Plan — int8 LeNet-5 Accelerator

Status: DRAFT. We'll fill in the details in Phases 2 and 5.

## 1. Reference model
`python/golden_model.py`: integer-only Python model that does exactly the same math
as the hardware. Every check compares the RTL against this model.

## 2. Two separate metrics
- **Correctness:** RTL output == golden output, bit for bit. Target 100%. Any miss is a bug.
- **Accuracy:** predicted digit == true label. About 98–99%. Measures the model, not the RTL.

## 3. Levels of testing
| Level | Tool | What |
|---|---|---|
| Unit | Verilator / plain SV | Each block (MAC, requant, pool, address gen…) vs Python |
| Integration | UVM in xsim | Full `cnn_top`, per-layer + final outputs vs golden vectors |
| Hardware | Board + ILA | Same images over UART, compare to simulation |

## 4. Features to verify  (expand in Phase 5)
- [ ] Each layer's output matches golden
- [ ] Rounding and saturation behavior
- [ ] Input handshake with random stalls
- [ ] Back-to-back images
- [ ] Reset in the middle of an inference
- [ ] Corner-case images: all zero, all max, checkerboard, random noise

## 5. Functional coverage goals  (expand in Phase 5)
- Every class 0–9 predicted at least once
- Saturation hit in every layer
- Stall seen during every layer
- Reset seen during every layer

## 6. Assertions (SVA)  (expand in Phase 5)
- Data stable while valid=1 and ready=0
- `done` high for exactly one cycle
- No X on outputs after reset
