"""
perf_model.py  -  Phase 3: estimate cycles and memory for different P.

P = number of parallel MAC lanes. Each lane computes a DIFFERENT output
channel (conv) or neuron (fc); all lanes share the same input value each cycle.

The model assumes the Phase 3 architecture (docs/design_spec.md section 6):
  * per group of P outputs: K cycles of MACs (one input value per cycle)
    + PIPE cycles of pipeline fill + P cycles to write the P results
  * pooling is a separate pass: 4 reads per output
  * argmax: one score per cycle

Run:  python python/perf_model.py
"""

import math

PIPE = 5          # cycles of pipeline latency per group (BRAM read, multiply, add, requant)
CLOCK_MHZ = 100

# name, type, out_positions, out_channels, K (inputs per output)
LAYERS = [
    ("conv1", "conv", 24 * 24, 6, 1 * 5 * 5),
    ("pool1", "pool", 6 * 12 * 12, None, 4),
    ("conv2", "conv", 8 * 8, 16, 6 * 5 * 5),
    ("pool2", "pool", 16 * 4 * 4, None, 4),
    ("fc1", "fc", 1, 120, 256),
    ("fc2", "fc", 1, 84, 120),
    ("fc3", "fc", 1, 10, 84),
]

# Block RAM (BRAM36) shapes on Artix-7: depth x width
BRAM36_SHAPES = [(32768, 1), (16384, 2), (8192, 4), (4096, 9), (2048, 18),
                 (1024, 36), (512, 72)]


def bram36_count(depth, width):
    """Fewest BRAM36 blocks that hold a depth x width memory."""
    return min(math.ceil(width / w) * math.ceil(depth / d) for d, w in BRAM36_SHAPES)


def model(P):
    cycles, macs_done, weight_words, bias_words, rows = 0, 0, 0, 0, []
    for name, kind, pos, oc, K in LAYERS:
        if kind == "pool":
            c = pos * K + PIPE
            rows.append((name, c, "-"))
        else:
            groups = math.ceil(oc / P)
            c = pos * groups * (K + PIPE + P)
            macs_done += pos * oc * K
            weight_words += groups * K
            bias_words += groups
            rows.append((name, c, groups))
        cycles += c
    cycles += 10 + PIPE  # argmax
    weight_bram = bram36_count(weight_words, P * 8)
    fmap_bram = 2 * bram36_count(4096, 8)           # two ping-pong buffers
    lane_util = macs_done / (cycles * P)
    return dict(P=P, cycles=cycles, us=cycles / CLOCK_MHZ, rows=rows,
                weight_words=weight_words, weight_width=P * 8,
                weight_bram=weight_bram, bias_words=bias_words,
                bram_total=weight_bram + fmap_bram, dsp=P, util=lane_util)


if __name__ == "__main__":
    print(f"{'P':>3} {'cycles':>9} {'time':>9} {'DSP':>4} {'weight ROM':>16} "
          f"{'BRAM36':>7} {'lane busy':>9}")
    for P in [1, 2, 4, 8, 16]:
        m = model(P)
        rom = f"{m['weight_words']}x{m['weight_width']}"
        print(f"{P:3d} {m['cycles']:9,d} {m['us']:7.0f}us {m['dsp']:4d} {rom:>16} "
              f"{m['bram_total']:7d} {m['util']*100:8.0f}%")
    print("\nPer-layer cycles for P = 8:")
    for name, c, g in model(8)["rows"]:
        print(f"  {name:6s} {c:8,d} cycles   groups: {g}")
    print("\nReference design: 124.5 BRAM36, 166 DSP")
