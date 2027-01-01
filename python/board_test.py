"""
board_test.py  -  Phase 6/7: hardware-in-the-loop check of the REAL board.

Sends MNIST test images to the FPGA over the USB-UART and compares every reply
with the Python golden model: the class AND all 10 scores must match exactly,
just like in simulation.

Run from the repo root (venv active, bitstream loaded on the board):
    python python/board_test.py              # 200 images
    python python/board_test.py --n 1000 --port COM5
"""

import argparse
import os
import time

import numpy as np

import board_link

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--port", default=None)
    args = ap.parse_args()

    mn = np.load(os.path.join(HERE, "data", "mnist_uint8.npz"))
    imgs, labels = mn["test_x"][:args.n], mn["test_y"][:args.n]
    board = board_link.Board(args.port)
    print(f"Board on {board.port}: sending {len(imgs)} MNIST test images")

    exact = correct = 0
    t0 = time.time()
    for i, (img, lab) in enumerate(zip(imgs, labels)):
        cls, scores, _ = board.classify(img)
        g_cls, g_scores = board_link.golden(img)
        if scores == g_scores and cls == g_cls:
            exact += 1
        elif exact + 5 > i:                          # show the first few mismatches
            print(f"  image {i}: board class {cls} scores {scores[:3]}..., golden {g_cls} {g_scores[:3]}...")
        correct += (cls == lab)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1} images: {exact} bit-exact, accuracy {correct}/{i + 1}")
    secs = time.time() - t0
    board.close()

    print(f"\nBit-exact vs golden model : {exact} / {len(imgs)}")
    print(f"Accuracy vs true labels   : {correct} / {len(imgs)} ({100 * correct / len(imgs):.2f}%)")
    print(f"Time per image            : {1000 * secs / len(imgs):.1f} ms (mostly the 115200-baud UART)")
    print("PASS" if exact == len(imgs) else "FAIL")


if __name__ == "__main__":
    main()
