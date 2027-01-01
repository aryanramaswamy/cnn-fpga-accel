"""
board_link.py  -  Phase 6: everything the PC needs to talk to the board.

  preprocess(img)       turn a drawing into a 28x28 MNIST-style image
  find_port()           guess which COM port is the Nexys A7
  Board(port).classify(img28) -> (class, scores)   over the USB-UART
  golden(img28)         same answer from the Python golden model (no board)

Protocol (board_top.sv): send 784 bytes, receive 42 bytes:
  0xA5, class, then 10 scores as 4-byte little-endian signed ints.
"""

import os
import struct
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BAUD = 115200
REPLY_LEN = 42


# ---------------------------------------------------------------------------
# Make a drawing look like MNIST
# ---------------------------------------------------------------------------
def preprocess(img):
    """img: 2-D array (any size), 0 = background, larger = ink.
    MNIST digits were made like this: crop to the ink, scale the longest side to
    20 pixels (keeping the shape), put it in a 28x28 frame, then shift it so its
    center of mass is in the middle. Drawings that skip this get misread a lot."""
    from PIL import Image

    a = np.asarray(img, dtype=np.float64)
    if a.max() <= 0:
        return np.zeros((28, 28), np.uint8)
    rows = np.where(a.max(axis=1) > 0)[0]
    cols = np.where(a.max(axis=0) > 0)[0]
    a = a[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]            # crop to the ink

    h, w = a.shape
    scale = 20.0 / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    small = Image.fromarray((a / a.max() * 255).astype(np.uint8)).resize((nw, nh), Image.LANCZOS)
    small = np.asarray(small, dtype=np.float64)

    out = np.zeros((28, 28))
    top, left = (28 - nh) // 2, (28 - nw) // 2
    out[top:top + nh, left:left + nw] = small

    # shift so the center of mass lands on (14, 14)
    ys, xs = np.indices(out.shape)
    m = out.sum()
    cy, cx = (ys * out).sum() / m, (xs * out).sum() / m
    dy, dx = int(round(14 - cy)), int(round(14 - cx))
    shifted = np.zeros_like(out)                       # shift, filling with black (no wrap-around)
    ys_src = slice(max(0, -dy), min(28, 28 - dy)); ys_dst = slice(max(0, dy), min(28, 28 + dy))
    xs_src = slice(max(0, -dx), min(28, 28 - dx)); xs_dst = slice(max(0, dx), min(28, 28 + dx))
    shifted[ys_dst, xs_dst] = out[ys_src, xs_src]
    return np.clip(shifted, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Serial port
# ---------------------------------------------------------------------------
def find_port():
    """Digilent boards use an FTDI USB chip (vendor ID 0x0403)."""
    from serial.tools import list_ports
    ports = list(list_ports.comports())
    ftdi = [p for p in ports if p.vid == 0x0403]
    if ftdi:
        return sorted(ftdi, key=lambda p: p.device)[-1].device    # the UART is usually the last one
    return ports[-1].device if ports else None


def parse_reply(data):
    if len(data) != REPLY_LEN:
        raise IOError(f"expected {REPLY_LEN} reply bytes, got {len(data)} (is the bitstream loaded?)")
    if data[0] != 0xA5:
        raise IOError(f"bad reply header 0x{data[0]:02x}")
    cls = data[1]
    scores = list(struct.unpack("<10i", bytes(data[2:42])))
    return cls, scores


class Board:
    def __init__(self, port=None, baud=BAUD):
        import serial
        port = port or find_port()
        if port is None:
            raise IOError("no serial port found - is the board plugged in and powered on?")
        self.port = port
        self.ser = serial.Serial(port, baud, timeout=2)
        time.sleep(0.1)
        self.ser.reset_input_buffer()

    def classify(self, img28):
        """Send one 28x28 uint8 image, return (class, scores, seconds)."""
        t0 = time.time()
        self.ser.reset_input_buffer()
        self.ser.write(np.asarray(img28, np.uint8).tobytes())    # 784 bytes, row by row
        cls, scores = parse_reply(self.ser.read(REPLY_LEN))
        return cls, scores, time.time() - t0

    def close(self):
        self.ser.close()


# ---------------------------------------------------------------------------
# Golden model, for comparison
# ---------------------------------------------------------------------------
_Q = None
def golden(img28):
    global _Q
    from golden_model import int_forward, load_quant
    if _Q is None:
        _Q = load_quant(os.path.join(HERE, "weights_int.npz"))
    r = int_forward(_Q, np.asarray(img28, np.uint8)[None])
    return int(r["cls"][0]), [int(v) for v in r["scores"][0]]
