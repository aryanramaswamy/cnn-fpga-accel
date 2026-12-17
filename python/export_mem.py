"""
export_mem.py  -  Phase 2, step 3: write .mem files for the RTL and testbenches.

A .mem file is plain text, one value per line, in hex. Verilog's $readmemh
loads it into a memory array. Negative numbers are written in two's
complement (e.g. -1 as an 8-bit value is "ff").

Run from the repo root:
    python python/export_mem.py            (1000 test images, the default)
    python python/export_mem.py --n 10000  (all of them)

Creates mem/weights/  : conv1_w.mem, conv1_b.mem, ... fc3_b.mem
        mem/vectors/  : images.mem, expected_scores.mem, expected_class.mem,
                        labels.txt, and per-layer files for the first few images
"""

import argparse
import os

import numpy as np

from golden_model import int_forward, load_quant

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def write_mem(path, values, bits):
    """values: any-shape int array, written flat in C order (last index fastest)."""
    mask, digits = (1 << bits) - 1, bits // 4
    with open(path, "w") as f:
        for v in np.asarray(values).ravel():
            f.write(f"{int(v) & mask:0{digits}x}\n")


def corner_images():
    """Hand-made images that hit edge cases (they have no true label)."""
    zeros = np.zeros((28, 28), np.uint8)
    full = np.full((28, 28), 255, np.uint8)
    checker = ((np.indices((28, 28)).sum(0) % 2) * 255).astype(np.uint8)
    noise = np.random.default_rng(0).integers(0, 256, (28, 28), dtype=np.uint8)
    return np.stack([zeros, full, checker, noise])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000, help="MNIST test images to export")
    ap.add_argument("--layers", type=int, default=5,
                    help="how many images also get per-layer golden files")
    args = ap.parse_args()

    Q = load_quant(os.path.join(HERE, "weights_int.npz"))
    mn = np.load(os.path.join(HERE, "data", "mnist_uint8.npz"))

    # ---- weights: 8-bit, biases: 32-bit ------------------------------------
    wdir = os.path.join(ROOT, "mem", "weights"); os.makedirs(wdir, exist_ok=True)
    for L in ["conv1", "conv2", "fc1", "fc2", "fc3"]:
        # conv order: [out_ch][in_ch][ky][kx];  fc order: [out][in]
        write_mem(os.path.join(wdir, f"{L}_w.mem"), Q[f"{L}_w"], 8)
        write_mem(os.path.join(wdir, f"{L}_b.mem"), Q[f"{L}_b"], 32)
        print(f"  {L}: {Q[f'{L}_w'].size:6d} weights, {Q[f'{L}_b'].size:4d} biases")

    # ---- test vectors -------------------------------------------------------
    imgs = np.concatenate([mn["test_x"][:args.n], corner_images()])
    labels = np.concatenate([mn["test_y"][:args.n], [-1] * 4])   # -1 = no label
    res = int_forward(Q, imgs, keep_layers=True)

    vdir = os.path.join(ROOT, "mem", "vectors"); os.makedirs(vdir, exist_ok=True)
    write_mem(os.path.join(vdir, "images.mem"), imgs, 8)             # 784 lines/image
    write_mem(os.path.join(vdir, "expected_scores.mem"), res["scores"], 32)  # 10/image
    write_mem(os.path.join(vdir, "expected_class.mem"), res["cls"], 4)       # 1/image
    np.savetxt(os.path.join(vdir, "labels.txt"), labels, fmt="%d")

    ldir = os.path.join(vdir, "layers"); os.makedirs(ldir, exist_ok=True)
    for i in range(min(args.layers, len(imgs))):
        for k in ["conv1", "pool1", "conv2", "pool2", "fc1", "fc2"]:
            write_mem(os.path.join(ldir, f"img{i}_{k}.mem"), res[k][i], 8)
        write_mem(os.path.join(ldir, f"img{i}_scores.mem"), res["scores"][i], 32)

    print(f"\nExported {len(imgs)} images ({args.n} MNIST + 4 corner cases) "
          f"to mem/vectors/, per-layer files for the first {args.layers}.")


if __name__ == "__main__":
    main()
