"""
export_weights.py  -  Phase 2, step 1 (the ONLY Phase 2 script that needs PyTorch)

Converts the trained PyTorch weights into a plain numpy file, and saves the
MNIST images as raw 0..255 bytes. After this, every other script uses only
numpy, so the golden model never depends on PyTorch.

Run from the repo root:
    python python/export_weights.py
Creates:
    python/weights_float.npz          (commit this, it's small)
    python/data/mnist_uint8.npz       (ignored by git, re-creatable)
"""

import os

import numpy as np
import torch
from torchvision import datasets

from train import DATA_DIR, HERE

sd = torch.load(os.path.join(HERE, "lenet5_float.pt"), map_location="cpu")

# "conv1.weight" -> "conv1_weight" (npz keys can't contain dots nicely)
weights = {k.replace(".", "_"): v.numpy().astype(np.float32) for k, v in sd.items()}
np.savez(os.path.join(HERE, "weights_float.npz"), **weights)
for k, v in weights.items():
    print(f"  {k:14s} {str(v.shape):16s} min {v.min():+.3f}  max {v.max():+.3f}")

# MNIST as raw bytes (0..255), exactly what the FPGA will receive over UART.
test = datasets.MNIST(DATA_DIR, train=False, download=True)
train = datasets.MNIST(DATA_DIR, train=True, download=True)
np.savez_compressed(
    os.path.join(DATA_DIR, "mnist_uint8.npz"),
    test_x=test.data.numpy().astype(np.uint8),      # (10000, 28, 28)
    test_y=test.targets.numpy().astype(np.int64),   # (10000,)
    train_x=train.data.numpy().astype(np.uint8),    # (60000, 28, 28)
    train_y=train.targets.numpy().astype(np.int64),
)
print("\nSaved python/weights_float.npz and python/data/mnist_uint8.npz")
