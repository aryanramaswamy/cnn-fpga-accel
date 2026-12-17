"""
golden_model.py  -  Phase 2: the reference models (numpy only)

Two models of the SAME network:

  float_forward()  ordinary decimal math, same as PyTorch.
                   Used to calibrate number ranges and as a sanity check.

  int_forward()    INTEGER-ONLY math that copies the hardware exactly:
                   int8 weights, uint8 activations, int32 accumulators,
                   shift-based rescaling with round-half-up, clamp to 0..255.
                   This is the GOLDEN MODEL: the RTL must match it bit for bit.

Self-test (compares the fast version against slow, obvious loops):
    python python/golden_model.py --selftest
"""

import argparse

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

# Order of the layers that have weights
LAYERS = ["conv1", "conv2", "fc1", "fc2", "fc3"]


# ===========================================================================
# Building blocks shared by both models
# ===========================================================================
def conv5x5(x, w):
    """x: (N, C, H, W)   w: (O, C, 5, 5)   ->   (N, O, H-4, W-4)
    For every output pixel: sum over input channels and the 5x5 window of
    input * weight. Works for floats and for integers (int64)."""
    win = sliding_window_view(x, (5, 5), axis=(2, 3))  # (N, C, H-4, W-4, 5, 5)
    return np.einsum("nchwij,ocij->nohw", win, w)


def maxpool2x2(x):
    """(N, C, H, W) -> (N, C, H/2, W/2): biggest value in each 2x2 block."""
    N, C, H, W = x.shape
    return x.reshape(N, C, H // 2, 2, W // 2, 2).max(axis=(3, 5))


def flatten(x):
    """(N, 16, 4, 4) -> (N, 256) in channel -> row -> column order
    (same as PyTorch's torch.flatten). The hardware must read in this order."""
    return x.reshape(x.shape[0], -1)


# ===========================================================================
# Float model
# ===========================================================================
def float_forward(W, x, keep_acts=False, batch=500):
    """W: dict of float weights (keys like 'conv1_weight').
    x: (N, 28, 28) floats.  Returns (scores (N,10), acts) where acts holds the
    post-ReLU output of conv1, conv2, fc1, fc2 (used for calibration)."""
    relu = lambda z: np.maximum(z, 0)
    scores, acts = [], {k: [] for k in ["conv1", "conv2", "fc1", "fc2"]}
    for i in range(0, len(x), batch):
        a = x[i:i + batch, None].astype(np.float64)                # (n,1,28,28)
        a = relu(conv5x5(a, W["conv1_weight"]) + W["conv1_bias"][None, :, None, None])
        if keep_acts: acts["conv1"].append(a)
        a = maxpool2x2(a)
        a = relu(conv5x5(a, W["conv2_weight"]) + W["conv2_bias"][None, :, None, None])
        if keep_acts: acts["conv2"].append(a)
        a = flatten(maxpool2x2(a))
        a = relu(a @ W["fc1_weight"].T + W["fc1_bias"])
        if keep_acts: acts["fc1"].append(a)
        a = relu(a @ W["fc2_weight"].T + W["fc2_bias"])
        if keep_acts: acts["fc2"].append(a)
        scores.append(a @ W["fc3_weight"].T + W["fc3_bias"])
    acts = {k: np.concatenate(v) for k, v in acts.items()} if keep_acts else None
    return np.concatenate(scores), acts


# ===========================================================================
# Integer (golden) model
# ===========================================================================
INT32_MIN, INT32_MAX = -(2 ** 31), 2 ** 31 - 1


def requant(acc, shift):
    """Rescale an int32 accumulator back to an 8-bit activation.

    Hardware recipe (this is the exact rule the RTL must follow):
      1. add half of the step size   (round-half-up)
      2. arithmetic shift right by `shift`
      3. clamp to 0..255             (this ALSO does ReLU: negatives -> 0)
    """
    assert shift >= 1, "shift must be >= 1 (see quantize.py)"
    r = (acc + (1 << (shift - 1))) >> shift   # numpy >> on int64 is arithmetic
    return np.clip(r, 0, 255)


def _check_int32(name, acc, stats):
    lo, hi = int(acc.min()), int(acc.max())
    assert INT32_MIN <= lo and hi <= INT32_MAX, f"{name} accumulator overflows int32"
    if stats is not None:
        stats[name] = max(stats.get(name, 0), abs(lo), abs(hi))


def int_forward(Q, img, keep_layers=False, stats=None, batch=500):
    """Q: dict from quantize.py (int weights 'conv1_w', int32 biases 'conv1_b',
          shifts 'conv1_shift', ...).
    img: (N, 28, 28) uint8 pixels, exactly what the FPGA receives.
    Returns dict with 'scores' (N,10) int32 and 'cls' (N,) and, if
    keep_layers, every intermediate layer output."""
    out = {"scores": [], "cls": []}
    if keep_layers:
        for k in ["conv1", "pool1", "conv2", "pool2", "fc1", "fc2"]:
            out[k] = []

    for i in range(0, len(img), batch):
        a = img[i:i + batch, None].astype(np.int64)            # (n,1,28,28) 0..255

        acc = conv5x5(a, Q["conv1_w"]) + Q["conv1_b"][None, :, None, None]
        _check_int32("conv1", acc, stats)
        c1 = requant(acc, Q["conv1_shift"])                      # (n,6,24,24)
        p1 = maxpool2x2(c1)                                      # (n,6,12,12)

        acc = conv5x5(p1, Q["conv2_w"]) + Q["conv2_b"][None, :, None, None]
        _check_int32("conv2", acc, stats)
        c2 = requant(acc, Q["conv2_shift"])                      # (n,16,8,8)
        p2 = maxpool2x2(c2)                                      # (n,16,4,4)

        f0 = flatten(p2)                                         # (n,256)
        acc = f0 @ Q["fc1_w"].T + Q["fc1_b"]; _check_int32("fc1", acc, stats)
        f1 = requant(acc, Q["fc1_shift"])                        # (n,120)
        acc = f1 @ Q["fc2_w"].T + Q["fc2_b"]; _check_int32("fc2", acc, stats)
        f2 = requant(acc, Q["fc2_shift"])                        # (n,84)

        # Last layer: no rescale, no ReLU. The raw int32 sums ARE the scores.
        scores = f2 @ Q["fc3_w"].T + Q["fc3_b"]; _check_int32("fc3", scores, stats)
        # argmax: on a tie, the LOWER digit wins (hardware must do the same)
        cls = scores.argmax(axis=1)

        out["scores"].append(scores); out["cls"].append(cls)
        if keep_layers:
            for k, v in zip(["conv1", "pool1", "conv2", "pool2", "fc1", "fc2"],
                            [c1, p1, c2, p2, f1, f2]):
                out[k].append(v)

    return {k: np.concatenate(v) for k, v in out.items()}


# ===========================================================================
# Self-test: fast numpy version vs. slow, obvious loops (like conv_by_hand.py)
# ===========================================================================
def _slow_int_forward(Q, img):
    """One image, plain Python loops, no numpy tricks. Slow but obviously
    correct. If this and int_forward() agree, the fast version is trusted."""
    def conv(x, w, b, shift):
        C, H, Wd = len(x), len(x[0]), len(x[0][0])
        O = len(w)
        out = [[[0] * (Wd - 4) for _ in range(H - 4)] for _ in range(O)]
        for o in range(O):
            for y in range(H - 4):
                for xx in range(Wd - 4):
                    acc = int(b[o])
                    for c in range(C):
                        for ky in range(5):
                            for kx in range(5):
                                acc += int(x[c][y + ky][xx + kx]) * int(w[o][c][ky][kx])
                    r = (acc + (1 << (shift - 1))) >> shift
                    out[o][y][xx] = min(max(r, 0), 255)
        return out

    def pool(x):
        return [[[max(ch[2 * y][2 * xx], ch[2 * y][2 * xx + 1],
                      ch[2 * y + 1][2 * xx], ch[2 * y + 1][2 * xx + 1])
                  for xx in range(len(ch[0]) // 2)] for y in range(len(ch) // 2)]
                for ch in x]

    def fc(v, w, b, shift=None):
        res = []
        for o in range(len(w)):
            acc = int(b[o]) + sum(int(v[i]) * int(w[o][i]) for i in range(len(v)))
            if shift is not None:
                acc = min(max((acc + (1 << (shift - 1))) >> shift, 0), 255)
            res.append(acc)
        return res

    x = [img.tolist()]
    x = pool(conv(x, Q["conv1_w"].tolist(), Q["conv1_b"].tolist(), Q["conv1_shift"]))
    x = pool(conv(x, Q["conv2_w"].tolist(), Q["conv2_b"].tolist(), Q["conv2_shift"]))
    v = [x[c][y][xx] for c in range(16) for y in range(4) for xx in range(4)]
    v = fc(v, Q["fc1_w"].tolist(), Q["fc1_b"].tolist(), Q["fc1_shift"])
    v = fc(v, Q["fc2_w"].tolist(), Q["fc2_b"].tolist(), Q["fc2_shift"])
    return fc(v, Q["fc3_w"].tolist(), Q["fc3_b"].tolist())


def load_quant(path):
    d = np.load(path)
    return {k: (int(d[k]) if d[k].ndim == 0 else d[k].astype(np.int64)) for k in d.files}


def selftest(Q, images):
    fast = int_forward(Q, images)["scores"]
    for i, img in enumerate(images):
        slow = _slow_int_forward(Q, img)
        assert list(fast[i]) == slow, f"MISMATCH on image {i}:\n{list(fast[i])}\n{slow}"
        print(f"  image {i}: fast == slow  ✓   scores {slow}")
    print("Self-test passed: vectorized golden model matches the plain loops.")


if __name__ == "__main__":
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--n", type=int, default=3, help="images to self-test")
    args = ap.parse_args()
    if args.selftest:
        Q = load_quant(os.path.join(here, "weights_int.npz"))
        mn = np.load(os.path.join(here, "data", "mnist_uint8.npz"))
        selftest(Q, mn["test_x"][:args.n])
