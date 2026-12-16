"""
conv_by_hand.py  -  Phase 1 warm-up

Does one tiny convolution, one ReLU, one max-pool and one fully connected
neuron with plain Python loops, so you can see EXACTLY what the hardware
will have to do. No PyTorch needed.

Run:  python python/conv_by_hand.py
"""

import numpy as np

# ---------------------------------------------------------------------------
# 1) A tiny 6x6 "image". Bigger number = brighter pixel.
#    There's a vertical bright stripe in column 2.
# ---------------------------------------------------------------------------
image = np.array([
    [0, 0, 9, 0, 0, 0],
    [0, 0, 9, 0, 0, 0],
    [0, 0, 9, 0, 0, 0],
    [0, 0, 9, 0, 0, 0],
    [0, 0, 9, 0, 0, 0],
    [0, 0, 9, 0, 0, 0],
])

# ---------------------------------------------------------------------------
# 2) A 3x3 filter (also called a kernel). This one is a "vertical edge
#    detector": it gives a big positive number when the middle column is
#    brighter than its neighbors.
#    In LeNet-5 the filters are 5x5 and their numbers are LEARNED in training.
# ---------------------------------------------------------------------------
kernel = np.array([
    [-1, 2, -1],
    [-1, 2, -1],
    [-1, 2, -1],
])
bias = -1


def conv2d(img, k, b):
    """Slide the kernel over the image. At each position: multiply the
    overlapping numbers pairwise, add them all up, add the bias.
    Each multiply-then-add is one MAC (multiply-accumulate)."""
    H, W = img.shape
    K = k.shape[0]
    out_h, out_w = H - K + 1, W - K + 1      # "no padding" -> output shrinks
    out = np.zeros((out_h, out_w), dtype=int)
    macs = 0
    for y in range(out_h):                   # every output row
        for x in range(out_w):               # every output column
            acc = 0
            for ky in range(K):              # every kernel row
                for kx in range(K):          # every kernel column
                    acc += img[y + ky, x + kx] * k[ky, kx]
                    macs += 1
            out[y, x] = acc + b
    return out, macs


def relu(a):
    """ReLU: negative numbers become 0, positive numbers stay the same."""
    return np.maximum(a, 0)


def maxpool2x2(a):
    """Split into 2x2 blocks and keep only the biggest number in each block.
    Halves the width and height."""
    H, W = a.shape
    out = np.zeros((H // 2, W // 2), dtype=a.dtype)
    for y in range(0, H, 2):
        for x in range(0, W, 2):
            out[y // 2, x // 2] = a[y:y + 2, x:x + 2].max()
    return out


conv_out, macs = conv2d(image, kernel, bias)
print("Image (6x6):\n", image)
print("\nAfter 3x3 conv + bias (4x4):\n", conv_out)
print(f"   -> that took {macs} multiply-accumulates (MACs)")

relu_out = relu(conv_out)
print("\nAfter ReLU (negatives -> 0):\n", relu_out)

pool_out = maxpool2x2(relu_out)
print("\nAfter 2x2 max-pool (2x2):\n", pool_out)

# ---------------------------------------------------------------------------
# 3) Flatten + one fully connected (FC) neuron.
#    Flatten = lay the 2x2 grid out as a list of 4 numbers.
#    A neuron = weighted sum of ALL its inputs + bias. Same MAC, no sliding.
# ---------------------------------------------------------------------------
flat = pool_out.flatten()
fc_weights = np.array([1, -1, 1, -1])
fc_bias = 0
neuron = int(np.dot(flat, fc_weights) + fc_bias)
print("\nFlattened:", flat)
print("One FC neuron = sum(inputs * weights) + bias =", neuron)

# ---------------------------------------------------------------------------
# 4) Cross-check our loop conv against numpy's built-in sliding window.
# ---------------------------------------------------------------------------
from numpy.lib.stride_tricks import sliding_window_view
check = (sliding_window_view(image, (3, 3)) * kernel).sum(axis=(2, 3)) + bias
assert np.array_equal(check, conv_out), "mismatch!"
print("\nLoop version matches numpy version. ✓")
