# FPGA build and board

## Build

`scripts\build.bat` runs Vivado 2025.2 in batch mode (`scripts/build.tcl`): project
creation, synthesis, place and route, bitstream, reports (`build/vivado/reports/`).
`scripts\program.bat` loads the bitstream over USB (JTAG).

| Resource (xc7a100tcsg324-1) | Used | Available | Util |
|---|---|---|---|
| Slice LUTs | 1,294 | 63,400 | 2.0% |
| Slice registers | 1,668 | 126,800 | 1.3% |
| Block RAM tiles | 19.5 | 135 | 14.4% |
| DSPs | 9 | 240 | 3.8% |

- **BRAM**: weight ROM 16 (5,653 × 64 bits; Vivado stacks it 8 wide × 2 deep, so
  the Phase 3 estimate of 12 was optimistic), feature-map buffers 2, bias ROM 1.5.
- **DSPs**: 8 MAC lanes (`use_dsp`) + 1 for the output-address multiply, done once per group.
- **Timing**: 100 MHz met, setup WNS +0.660 ns, hold WHS +0.026 ns.

## Timing closure

The first build missed 100 MHz by 2.8 ns. The critical path was the engine's input
address, `c*HWIN + (y+ky)*WIN + (x+kx)`: two chained DSP multipliers plus an adder
feeding a BRAM address port, 12.0 ns.

The loops walk memory in a fixed pattern, so each address is the previous one plus a
small step (strength reduction):

| Event | Engine input address |
|---|---|
| next `kx` | +1 |
| next `ky` | +(WIN - 4) |
| next input channel | +(HWIN - 4·WIN - 4) |
| next group, same position | back to the position's first pixel |
| next position | +1, or +(WIN - WOUT + 1) at the end of a row |

The pool unit uses a block pointer instead: reads at +0, +1, +W, +W+1, then +2 to the
next block or +W+2 at the end of a row (which also lands on the next channel, since
channels are stored back to back). The output address is multiplied once into a
register, then +HWOUT per lane.

All unit tests passed with identical cycle counts, the rebuild met timing with
+0.66 ns of slack, and moving the MAC lanes onto DSPs cut LUTs from 2,352 to 1,294.
The worst path is now BRAM output -> buffer select LUT -> DSP input (5.1 ns, 1 logic
level). Going faster would mean enabling the BRAM output register (one more cycle of latency).

| | First build | After the fix |
|---|---|---|
| Setup WNS | -2.804 ns | **+0.660 ns** |
| LUTs | 2,352 | 1,294 |
| DSPs | 6 (all address multiplies) | 9 (8 MAC lanes + 1) |

## Board interface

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
- Pins: `constraints/nexys_a7.xdc`, taken from Digilent's Nexys-A7-100T master XDC.

## Hardware test

`python python\board_test.py` sends MNIST test images over the USB-UART and compares
every reply (class and all 10 scores) with the golden model:

| Images | Bit-exact vs. golden model | Accuracy | Time per image |
|---|---|---|---|
| 200 | 200 / 200 | 99.0% (198 / 200) | 80.4 ms |
| 1,000 | **1,000 / 1,000** | 98.2% (982 / 1,000) | 80.3 ms |

Almost all of the 80 ms is the 115,200-baud link (784 bytes in, 42 out); the
accelerator itself takes 0.43 ms. The 98.2% on the first 1,000 images is exactly what
the golden model and the RTL simulation score on the same images (the first 200
happen to be easier). On all 10,000 test images the golden model scores 98.89%.
