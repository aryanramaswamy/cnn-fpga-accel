"""
gen_unit_vectors.py  -  Phase 4: test cases for the mac_lane + requant unit test.

Each test case is one complete output value: a bias, K (weight, activation)
pairs, a shift, and the answers the golden model gives:
    expected_acc = bias + sum(weight * act)        (int32)
    expected_out = requant(expected_acc, shift)    (uint8)

Three kinds of cases:
  1. directed  - hand-picked edge cases (rounding ties, saturation, extremes)
  2. random    - random lengths, values and shifts
  3. real      - copied out of the actual network running on real MNIST images
                 (only if weights_int.npz and mnist_uint8.npz exist)

Run from the repo root:
    python python/gen_unit_vectors.py
Writes mem/unit/mac_requant_vectors.txt
File format (decimal, whitespace separated):
    first line:  number_of_cases
    per case:    K shift bias expected_acc expected_out
                 then K lines of: weight act
"""

import os

import numpy as np

from golden_model import load_quant, int_forward, requant

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
rng = np.random.default_rng(1234)


def make_case(w, a, bias, shift):
    w = np.asarray(w, np.int64); a = np.asarray(a, np.int64)
    acc = int(bias) + int((w * a).sum())
    assert -(2 ** 31) <= acc < 2 ** 31
    out = int(requant(np.array([acc]), int(shift))[0])
    return dict(w=w, a=a, bias=int(bias), shift=int(shift), acc=acc, out=out)


def directed():
    cases = []
    # One input, so acc is easy to work out by hand
    cases.append(make_case([3], [5], 0, 1))          # 15 -> (15+1)>>1 = 8
    cases.append(make_case([-1], [255], 0, 1))       # -255 -> negative -> 0
    cases.append(make_case([127], [255], 0, 1))      # 32385 -> huge -> 255
    # Rounding ties: acc exactly halfway between two outputs rounds UP
    for s in [1, 2, 7, 8, 9]:
        cases.append(make_case([1], [0], (2 * 10 + 1) << (s - 1), s))  # 10.5 -> 11
    # Negative tie: -0.5 rounds up to 0 (stays 0 after the clamp)
    cases.append(make_case([1], [0], -(1 << 7), 8))
    # Exactly 255.5 -> rounds to 256 -> saturates to 255
    cases.append(make_case([1], [0], (2 * 255 + 1) << 7, 8))
    # Exactly 254.4 vs 254.5
    cases.append(make_case([1], [0], int(254.4 * 256), 8))
    cases.append(make_case([1], [0], int(254.5 * 256), 8))
    # Longest sums with extreme values (fc1 has K = 256)
    cases.append(make_case([127] * 256, [255] * 256, 0, 9))
    cases.append(make_case([-128] * 256, [255] * 256, 0, 9))
    cases.append(make_case([-128] * 256, [255] * 256, (1 << 30), 9))
    # act = 0 everywhere: result is just the bias
    cases.append(make_case([-128] * 25, [0] * 25, 12345, 7))
    # Big bias near int32 limits
    cases.append(make_case([0], [0], 2 ** 31 - 2 ** 20, 15))
    cases.append(make_case([0], [0], -(2 ** 31) + 2 ** 20, 15))
    return cases


def random_cases(n):
    cases = []
    for _ in range(n):
        K = int(rng.choice([1, 2, 25, 84, 120, 150, 256, int(rng.integers(1, 257))]))
        w = rng.integers(-128, 128, K)
        a = rng.integers(0, 256, K)
        bias = int(rng.integers(-(2 ** 20), 2 ** 20))
        shift = int(rng.integers(1, 16))
        cases.append(make_case(w, a, bias, shift))
    return cases


def real_cases(n_per_layer):
    """Take actual output values from the network on real images."""
    wpath = os.path.join(HERE, "weights_int.npz")
    mpath = os.path.join(HERE, "data", "mnist_uint8.npz")
    if not (os.path.exists(wpath) and os.path.exists(mpath)):
        print("  (no weights_int.npz / mnist_uint8.npz: skipping real cases)")
        return []
    Q = load_quant(wpath)
    imgs = np.load(mpath)["test_x"][:20]
    R = int_forward(Q, imgs, keep_layers=True)
    cases = []
    for _ in range(n_per_layer):
        i = int(rng.integers(len(imgs)))
        # conv1: input = image, one output pixel
        o, y, x = rng.integers(6), rng.integers(24), rng.integers(24)
        win = imgs[i][y:y + 5, x:x + 5].ravel()
        c = make_case(Q["conv1_w"][o].ravel(), win, Q["conv1_b"][o], Q["conv1_shift"])
        assert c["out"] == R["conv1"][i, o, y, x]; cases.append(c)
        # conv2: input = pool1 (6 channels), one output pixel
        o, y, x = rng.integers(16), rng.integers(8), rng.integers(8)
        win = R["pool1"][i][:, y:y + 5, x:x + 5].ravel()   # order c, ky, kx
        c = make_case(Q["conv2_w"][o].ravel(), win, Q["conv2_b"][o], Q["conv2_shift"])
        assert c["out"] == R["conv2"][i, o, y, x]; cases.append(c)
        # fc1: input = flattened pool2
        o = rng.integers(120)
        c = make_case(Q["fc1_w"][o], R["pool2"][i].ravel(), Q["fc1_b"][o], Q["fc1_shift"])
        assert c["out"] == R["fc1"][i, o]; cases.append(c)
        # fc2: input = fc1 output
        o = rng.integers(84)
        c = make_case(Q["fc2_w"][o], R["fc1"][i], Q["fc2_b"][o], Q["fc2_shift"])
        assert c["out"] == R["fc2"][i, o]; cases.append(c)
    return cases


def main():
    d, r, real = directed(), random_cases(500), real_cases(50)
    cases = d + r + real
    out_dir = os.path.join(ROOT, "mem", "unit"); os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "mac_requant_vectors.txt")
    with open(path, "w") as f:
        f.write(f"{len(cases)}\n")
        for c in cases:
            f.write(f"{len(c['w'])} {c['shift']} {c['bias']} {c['acc']} {c['out']}\n")
            for w, a in zip(c["w"], c["a"]):
                f.write(f"{w} {a}\n")
    print(f"Wrote {len(cases)} cases ({len(d)} directed, {len(r)} random, "
          f"{len(real)} from the real network) to mem/unit/mac_requant_vectors.txt")


if __name__ == "__main__":
    main()
