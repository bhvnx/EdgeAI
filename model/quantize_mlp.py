"""Step 2 of the roadmap: post-training int8 quantization of the MNIST MLP.

Usage (from the repo root, after train_mlp.py):
    python model/quantize_mlp.py                       # per-tensor weight scales
    python model/quantize_mlp.py --granularity channel # one scale per output neuron

The integer math here is written out by hand (not torch.quantization) so it is
exactly what the C++ reference (step 4) and the HLS kernel (step 5) will do:

    input     x0 = raw MNIST pixel, uint8 0..255        (scale 1/255)
    FC1, FC2  acc = sum(x[k] * W[n][k]) + b[n]          int8 x uint8 -> int32
              y   = clamp((acc * m[n] + round) >> shift[n], 0, 255)
                    (requantize to uint8; the clamp at 0 is the ReLU)
    FC3       logits = int32 accumulator, no requantize
    output    predicted digit = argmax(logits)

Weights are int8 in -127..127, symmetric (no zero point). Activations after
ReLU are never negative, so they are stored as uint8 0..255. Each requantize
scale M = s_in * s_w / s_out is turned into an integer multiplier m with
M_BITS bits and a right shift, so hardware needs no floating point.

Outputs, in model/out/:
    mlp_int8.pt         integer weights, biases, m, shift and all scales (used by step 3)
    quant_report.json   accuracy, accumulator ranges and saturation per layer
"""

import argparse
import json
import math

import torch
from torchvision import datasets

from train_mlp import DATA_DIR, MLP, OUT_DIR

M_BITS = 15      # requantize multiplier width: m is in [2^14, 2^15)
W_MAX = 127      # int8 weights in -127..127
A_MAX = 255      # uint8 activations in 0..255


def load_mnist(train):
    ds = datasets.MNIST(DATA_DIR, train=train, download=True)
    return ds.data.reshape(-1, 784), ds.targets      # uint8 pixels, int labels


def calibrate(model, x_calib, percentile):
    """Float activation ranges after fc1+ReLU and fc2+ReLU on calibration images."""
    with torch.no_grad():
        h1 = torch.relu(model.fc1(x_calib.float() / 255))
        h2 = torch.relu(model.fc2(h1))
    def top(h):
        return h.max().item() if percentile >= 100 else torch.quantile(h.flatten(), percentile / 100).item()
    return top(h1), top(h2)


def quantize_weights(w, granularity):
    """Symmetric int8. Returns int8 weights and the scale per row (shape [out] or [1])."""
    if granularity == "tensor":
        s = w.abs().max().reshape(1) / W_MAX
    else:
        s = w.abs().amax(dim=1) / W_MAX
    s = torch.clamp(s, min=1e-12)
    wq = torch.clamp(torch.round(w / s[:, None] if s.numel() > 1 else w / s), -W_MAX, W_MAX)
    return wq.to(torch.int8), s.double()


def to_mult_shift(M):
    """Write each real M > 0 as m * 2^-shift, m an M_BITS-bit integer."""
    ms, shifts = [], []
    for v in M.tolist():
        f, e = math.frexp(v)                 # v = f * 2^e, f in [0.5, 1)
        m = round(f * (1 << M_BITS))
        shift = M_BITS - e
        if m == (1 << M_BITS):               # rounding overflowed the width
            m //= 2
            shift -= 1
        ms.append(m)
        shifts.append(shift)
    return torch.tensor(ms, dtype=torch.int64), torch.tensor(shifts, dtype=torch.int64)


def fc_int(x, wq, bq):
    """Integer FC layer. float64 matmul is exact here: every sum stays far below 2^53."""
    return (x.double() @ wq.double().T).round().to(torch.int64) + bq


def requant(acc, m, shift):
    """(acc * m + 2^(shift-1)) >> shift, then clamp to uint8 (includes ReLU)."""
    half = torch.ones_like(shift) << (shift - 1)
    y = (acc * m + half) >> shift
    return torch.clamp(y, 0, A_MAX)


def build(model, granularity, a1_max, a2_max):
    s0 = 1.0 / 255                                  # input pixel scale
    s1, s2 = a1_max / A_MAX, a2_max / A_MAX         # activation scales after FC1, FC2
    q = {"granularity": granularity, "M_BITS": M_BITS, "s_act": [s0, s1, s2]}
    s_in = [s0, s1, s2]
    s_out = [s1, s2, None]
    for i, layer in enumerate([model.fc1, model.fc2, model.fc3], start=1):
        # FC3 always uses one scale: argmax compares its raw int32 outputs, which is
        # only valid when all 10 outputs share the same scale.
        wq, sw = quantize_weights(layer.weight.detach().double(), "tensor" if i == 3 else granularity)
        acc_scale = s_in[i - 1] * sw                # real value of one accumulator step
        bq = torch.round(layer.bias.detach().double() / acc_scale).to(torch.int64)
        q[f"W{i}"], q[f"b{i}"], q[f"s_w{i}"] = wq, bq, sw
        if s_out[i - 1] is not None:
            m, shift = to_mult_shift(acc_scale / s_out[i - 1])
            q[f"m{i}"], q[f"shift{i}"] = m, shift
    return q


def forward_int(q, x):
    """Bit-exact integer forward pass. Returns every layer's output for checking."""
    x0 = x.to(torch.int64)
    acc1 = fc_int(x0, q["W1"], q["b1"])
    x1 = requant(acc1, q["m1"], q["shift1"])
    acc2 = fc_int(x1, q["W2"], q["b2"])
    x2 = requant(acc2, q["m2"], q["shift2"])
    logits = fc_int(x2, q["W3"], q["b3"])
    return {"acc1": acc1, "x1": x1, "acc2": acc2, "x2": x2, "logits": logits}


def bits_needed(t):
    """Signed bits to hold every value of t."""
    v = max(abs(t.min().item()), abs(t.max().item()), 1)
    return math.ceil(math.log2(v + 1)) + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--granularity", choices=["tensor", "channel"], default="tensor",
                    help="one weight scale per layer, or one per output neuron (row)")
    ap.add_argument("--calib", type=int, default=1000, help="training images used for calibration")
    ap.add_argument("--percentile", type=float, default=100.0,
                    help="activation range: 100 = max, e.g. 99.99 clips rare outliers")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    model = MLP()
    model.load_state_dict(torch.load(OUT_DIR / "mlp_fp32.pt", map_location="cpu"))
    model.eval()

    x_train, _ = load_mnist(train=True)
    x_test, y_test = load_mnist(train=False)
    g = torch.Generator().manual_seed(args.seed)
    x_calib = x_train[torch.randperm(len(x_train), generator=g)[: args.calib]]

    with torch.no_grad():
        float_pred = model(x_test.float() / 255).argmax(1)
    float_acc = (float_pred == y_test).float().mean().item()

    a1_max, a2_max = calibrate(model, x_calib, args.percentile)

    # Evaluate both granularities so the choice is easy to see; save the chosen one.
    results = {}
    for gran in ["tensor", "channel"]:
        q = build(model, gran, a1_max, a2_max)
        out = forward_int(q, x_test)
        pred = out["logits"].argmax(1)
        results[gran] = {
            "q": q, "out": out,
            "acc": (pred == y_test).float().mean().item(),
            "agree": (pred == float_pred).float().mean().item(),
        }

    print(f"float32          test acc {float_acc * 100:.2f}%")
    for gran, r in results.items():
        mark = "  <- saved" if gran == args.granularity else ""
        print(f"int8 per-{gran:<7} test acc {r['acc'] * 100:.2f}%  "
              f"(drop {(float_acc - r['acc']) * 100:+.2f} pts, "
              f"same digit as float on {r['agree'] * 100:.2f}%){mark}")

    r = results[args.granularity]
    q, out = r["q"], r["out"]
    layers = []
    for i, (acc_key, x_key) in enumerate([("acc1", "x1"), ("acc2", "x2"), ("logits", None)], start=1):
        acc = out[acc_key]
        info = {
            "layer": f"fc{i}",
            "acc_min": acc.min().item(), "acc_max": acc.max().item(),
            "acc_bits_needed": bits_needed(acc),
            "bias_bits_needed": bits_needed(q[f"b{i}"]),
        }
        if x_key:
            info["saturated_at_255_pct"] = (out[x_key] == A_MAX).float().mean().item() * 100
            info["zero_after_relu_pct"] = (out[x_key] == 0).float().mean().item() * 100
            info["m_range"] = [q[f"m{i}"].min().item(), q[f"m{i}"].max().item()]
            info["shift_range"] = [q[f"shift{i}"].min().item(), q[f"shift{i}"].max().item()]
        layers.append(info)

    print(f"\nLayer details (per-{args.granularity}):")
    for L in layers:
        line = (f"  {L['layer']}: accumulator {L['acc_min']:,} .. {L['acc_max']:,} "
                f"({L['acc_bits_needed']} bits signed)")
        if "saturated_at_255_pct" in L:
            line += (f", output saturated {L['saturated_at_255_pct']:.2f}%, zero {L['zero_after_relu_pct']:.1f}%, "
                     f"m {L['m_range'][0]}..{L['m_range'][1]}, shift {L['shift_range'][0]}..{L['shift_range'][1]}")
        print(line)

    OUT_DIR.mkdir(exist_ok=True)
    torch.save(q, OUT_DIR / "mlp_int8.pt")
    report = {
        "granularity": args.granularity,
        "float_test_accuracy": float_acc,
        "int8_test_accuracy": {g_: results[g_]["acc"] for g_ in results},
        "agreement_with_float": {g_: results[g_]["agree"] for g_ in results},
        "calibration": {"images": args.calib, "percentile": args.percentile,
                        "fc1_relu_max": a1_max, "fc2_relu_max": a2_max},
        "activation_scales": q["s_act"],
        "M_BITS": M_BITS,
        "layers": layers,
    }
    (OUT_DIR / "quant_report.json").write_text(json.dumps(report, indent=2))
    print(f"\nSaved {OUT_DIR / 'mlp_int8.pt'} and quant_report.json")


if __name__ == "__main__":
    main()
