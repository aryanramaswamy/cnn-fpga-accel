"""
draw_app.py  -  Phase 6: draw a digit with the mouse, the FPGA recognizes it.

Run from the repo root (venv active):
    python python/draw_app.py                 # talk to the board (auto-detects the COM port)
    python python/draw_app.py --port COM5     # pick the port yourself
    python python/draw_app.py --sim           # no board: use the Python golden model

What you see:
  left   the drawing canvas (draw in white, thick strokes)
  middle the 28x28 image actually sent to the board, after MNIST-style preprocessing
  right  the predicted digit, the 10 scores as bars, and (with a board) whether the
         board's scores exactly match the golden model's
"""

import argparse
import tkinter as tk

import numpy as np
from PIL import Image, ImageDraw

import board_link

CANVAS = 280          # drawing area in screen pixels (10x the 28x28 image)
BRUSH = 11            # brush radius in pixels


class App:
    def __init__(self, root, board):
        self.board = board
        root.title("cnn-fpga-accel: draw a digit")

        # ---- left: drawing canvas, mirrored into a PIL image ----
        left = tk.Frame(root); left.grid(row=0, column=0, padx=10, pady=10)
        self.cv = tk.Canvas(left, width=CANVAS, height=CANVAS, bg="black", cursor="cross")
        self.cv.pack()
        self.img = Image.new("L", (CANVAS, CANVAS), 0)
        self.draw = ImageDraw.Draw(self.img)
        self.cv.bind("<B1-Motion>", self.paint)
        self.cv.bind("<Button-1>", self.paint)
        btns = tk.Frame(left); btns.pack(fill="x", pady=6)
        tk.Button(btns, text="Recognize", width=12, command=self.recognize).pack(side="left")
        tk.Button(btns, text="Clear", width=12, command=self.clear).pack(side="right")

        # ---- middle: what the board sees ----
        mid = tk.Frame(root); mid.grid(row=0, column=1, padx=10)
        tk.Label(mid, text="sent to board (28x28)").pack()
        self.preview = tk.Canvas(mid, width=140, height=140, bg="black"); self.preview.pack()

        # ---- right: answer ----
        right = tk.Frame(root); right.grid(row=0, column=2, padx=10)
        self.big = tk.Label(right, text="-", font=("Helvetica", 72, "bold")); self.big.pack()
        self.info = tk.Label(right, text=f"source: {board.port if board else 'golden model (--sim)'}",
                             justify="left"); self.info.pack()
        self.bars = tk.Canvas(right, width=260, height=200, bg="white"); self.bars.pack(pady=6)

    def paint(self, e):
        r = BRUSH
        self.cv.create_oval(e.x - r, e.y - r, e.x + r, e.y + r, fill="white", outline="white")
        self.draw.ellipse([e.x - r, e.y - r, e.x + r, e.y + r], fill=255)

    def clear(self):
        self.cv.delete("all"); self.preview.delete("all"); self.bars.delete("all")
        self.draw.rectangle([0, 0, CANVAS, CANVAS], fill=0)
        self.big.config(text="-")

    def show_preview(self, img28):
        self.preview.delete("all")
        for y in range(28):
            for x in range(28):
                v = int(img28[y, x])
                if v:
                    c = f"#{v:02x}{v:02x}{v:02x}"
                    self.preview.create_rectangle(x * 5, y * 5, x * 5 + 5, y * 5 + 5, fill=c, outline=c)

    def show_scores(self, scores, cls):
        self.bars.delete("all")
        s = np.array(scores, dtype=float)
        lo, hi = min(s.min(), 0), max(s.max(), 1)
        zero_y = 180 - (0 - lo) / (hi - lo) * 160
        for d in range(10):
            x0 = 10 + d * 25
            y = 180 - (s[d] - lo) / (hi - lo) * 160
            self.bars.create_rectangle(x0, min(y, zero_y), x0 + 18, max(y, zero_y),
                                       fill="#1d9e75" if d == cls else "#b3b3b3", outline="")
            self.bars.create_text(x0 + 9, 192, text=str(d))
        self.bars.create_line(5, zero_y, 255, zero_y, fill="#888")

    def recognize(self):
        img28 = board_link.preprocess(np.asarray(self.img))
        self.show_preview(img28)
        g_cls, g_scores = board_link.golden(img28)
        if self.board is None:
            cls, scores, note = g_cls, g_scores, "golden model (no board)"
        else:
            try:
                cls, scores, secs = self.board.classify(img28)
            except IOError as err:
                self.info.config(text=f"ERROR: {err}")
                return
            match = "scores match golden model: YES" if scores == g_scores else \
                    f"scores match golden model: NO (golden says {g_cls})"
            note = f"board on {self.board.port}, {secs * 1000:.0f} ms round trip\n{match}"
        self.big.config(text=str(cls))
        self.info.config(text=note)
        self.show_scores(scores, cls)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", help="serial port, e.g. COM5 (default: auto-detect)")
    ap.add_argument("--sim", action="store_true", help="no board: use the golden model")
    args = ap.parse_args()
    board = None if args.sim else board_link.Board(args.port)
    root = tk.Tk()
    App(root, board)
    root.mainloop()
    if board:
        board.close()


if __name__ == "__main__":
    main()
