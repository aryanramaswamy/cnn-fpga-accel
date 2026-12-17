"""
quantize.py  -  Phase 2, step 2: turn float weights into hardware integers.

Number format (see docs/design_spec.md section 4):
  * activations : uint8 (0..255), value = a_q / 2^fa     (fa = "fraction bits")
  * weights     : int8 (-128..127), value = w_q / 2^fw
  * biases      : int32, pre-scaled to the accumulator's scale 2^(fw + fa_in)
  * accumulator : int32
  * rescale     : out = clamp((acc + 2^(s-1)) >> s, 0, 255),  s = fw + fa_in - fa_out
                  (the clamp to 0 is the ReLU)
All scales are powers of two, so the hardware only ever SHIFTS, never divides.

Run from the repo root:
    python python/quantize.py
Creates:
    python/weights_int.npz     integer weights, biases and shifts (the golden model's input)
    python/quant_params.json   human-readable summary for the spec and the RTL
"""

import argparse
import json
import math
import os

import numpy as np

from golden_model import float_forward, int_forward

HERE = os.path.dirname(os.path.abspath(__file__))
FA_IN = 8   # input pixels 0..255 are read as pixel / 256


def frac_bits_for(max_abs, int_max):
    """Most fraction bits that still let max_abs fit under int_max."""
    return int(math.floor(math.log2(int_max / max_abs)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", type=int, default=2000,
                    help="training images used to measure activation ranges")
    ap.add_argument("--pct", type=float, default=100.0,
                    help="percentile of activations to fit (100 = the true max)")
    args = ap.parse_args()

    W = dict(np.load(os.path.join(HERE, "weights_float.npz")))
    mn = np.load(os.path.join(HERE, "data", "mnist_uint8.npz"))
    test_x, test_y = mn["test_x"], mn["test_y"]

    # ---- 1. Sanity check: numpy float model == PyTorch result --------------
    f_scores, _ = float_forward(W, test_x / 255.0)
    f_acc = (f_scores.argmax(1) == test_y).mean()
    print(f"Float model (numpy, x = pixel/255): {f_acc*100:.2f}%  "
          f"<- should equal train.py's final accuracy")

    # ---- 2. Calibrate: how big does each layer's output get? ---------------
    calib_x = mn["train_x"][:args.calib] / 256.0
    _, acts = float_forward(W, calib_x, keep_acts=True)
    act_max = {k: float(np.percentile(v, args.pct)) for k, v in acts.items()}

    # ---- 3. Pick fraction bits for weights (fw) and activations (fa) -------
    fa = {"input": FA_IN}
    for k in ["conv1", "conv2", "fc1", "fc2"]:
        fa[k] = frac_bits_for(act_max[k], 255)
    fa_in_of = {"conv1": fa["input"], "conv2": fa["conv1"],
                "fc1": fa["conv2"], "fc2": fa["fc1"], "fc3": fa["fc2"]}

    Q, summary = {}, {"FA_IN": FA_IN, "layers": {}}
    for L in ["conv1", "conv2", "fc1", "fc2", "fc3"]:
        w, b = W[f"{L}_weight"], W[f"{L}_bias"]
        fw = frac_bits_for(np.abs(w).max(), 127)
        wq = np.clip(np.round(w * 2 ** fw), -128, 127).astype(np.int64)
        bias_scale = fw + fa_in_of[L]
        bq = np.round(b * 2 ** bias_scale).astype(np.int64)
        assert np.abs(bq).max() < 2 ** 31, f"{L} bias overflows int32"
        Q[f"{L}_w"], Q[f"{L}_b"] = wq, bq

        info = {"fw": fw, "fa_in": fa_in_of[L], "bias_scale": bias_scale,
                "w_range": [int(wq.min()), int(wq.max())],
                "b_range": [int(bq.min()), int(bq.max())]}
        if L != "fc3":                      # fc3 keeps raw int32 scores
            s = fw + fa_in_of[L] - fa[L]
            assert s >= 1, f"{L}: shift {s} < 1, rethink formats"
            Q[f"{L}_shift"] = s
            info.update({"fa_out": fa[L], "shift": s, "act_max_float": act_max[L]})
        summary["layers"][L] = info

    # ---- 4. Run the integer golden model on all 10,000 test images ---------
    stats = {}
    res = int_forward(Q, test_x, stats=stats)
    i_acc = (res["cls"] == test_y).mean()
    agree = (res["cls"] == f_scores.argmax(1)).mean()
    for L in summary["layers"]:
        m = stats[L]
        summary["layers"][L]["max_abs_acc"] = m
        summary["layers"][L]["acc_bits_needed"] = int(m).bit_length() + 1  # + sign
    summary["accuracy_float"] = float(f_acc)
    summary["accuracy_int8"] = float(i_acc)

    # ---- 5. Report ----------------------------------------------------------
    print(f"\n{'layer':6s} {'fw':>3s} {'fa_in':>5s} {'fa_out':>6s} {'shift':>5s} "
          f"{'w range':>12s} {'acc bits':>8s}")
    for L, d in summary["layers"].items():
        print(f"{L:6s} {d['fw']:3d} {d['fa_in']:5d} {str(d.get('fa_out','-')):>6s} "
              f"{str(d.get('shift','-')):>5s} {str(tuple(d['w_range'])):>12s} "
              f"{d['acc_bits_needed']:8d}")
    print(f"\nFloat accuracy : {f_acc*100:.2f}%")
    print(f"Int8 accuracy  : {i_acc*100:.2f}%   (quantization loss "
          f"{(f_acc-i_acc)*100:+.2f} points)")
    print(f"Int8 agrees with float on {agree*100:.2f}% of images")

    np.savez(os.path.join(HERE, "weights_int.npz"), **Q)
    with open(os.path.join(HERE, "quant_params.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved python/weights_int.npz and python/quant_params.json")


if __name__ == "__main__":
    main()
