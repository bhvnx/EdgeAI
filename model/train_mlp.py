"""Step 1 of the roadmap: train a 784-128-64-10 MLP on MNIST in float32.

Usage (from the repo root):
    python model/train_mlp.py              # 10 epochs
    python model/train_mlp.py --epochs 20

Outputs, in model/out/:
    mlp_fp32.pt        trained weights (state_dict), used by step 2 (quantization)
    baseline.json      float test accuracy, weight count and MACs per layer

Input pixels are scaled to [0, 1] only (no mean/std normalization), so in
step 2 the input quantizes as simply uint8 pixel / 255.
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
OUT_DIR = HERE / "out"

LAYER_SIZES = [784, 128, 64, 10]  # must match the table in docs/edge-ai-roadmap.md


class MLP(nn.Module):
    def __init__(self, sizes=LAYER_SIZES):
        super().__init__()
        self.fc1 = nn.Linear(sizes[0], sizes[1])
        self.fc2 = nn.Linear(sizes[1], sizes[2])
        self.fc3 = nn.Linear(sizes[2], sizes[3])
        self.relu = nn.ReLU()

    def forward(self, x):
        x = x.flatten(1)                # 28x28 image -> 784 vector
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)              # 10 scores; argmax = predicted digit


def get_loaders(batch_size):
    tf = transforms.ToTensor()          # uint8 [0,255] -> float [0,1]
    train = datasets.MNIST(DATA_DIR, train=True, download=True, transform=tf)
    test = datasets.MNIST(DATA_DIR, train=False, download=True, transform=tf)
    return (DataLoader(train, batch_size=batch_size, shuffle=True),
            DataLoader(test, batch_size=1000))


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.numel()
    return correct / total


def layer_stats(model):
    rows = []
    for name, m in model.named_children():
        if isinstance(m, nn.Linear):
            w = m.weight.numel()
            rows.append({"layer": name, "shape": [m.out_features, m.in_features],
                         "weights": w, "biases": m.bias.numel(), "macs": w})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_loader, test_loader = get_loaders(args.batch_size)

    model = MLP().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    best_acc = 0.0
    OUT_DIR.mkdir(exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, running = time.time(), 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            running += loss.item() * y.numel()
        acc = evaluate(model, test_loader, device)
        print(f"epoch {epoch:2d}  loss {running / len(train_loader.dataset):.4f}  "
              f"test acc {acc * 100:.2f}%  ({time.time() - t0:.1f}s)")
        if acc > best_acc:              # keep the best epoch's weights
            best_acc = acc
            torch.save(model.state_dict(), OUT_DIR / "mlp_fp32.pt")

    stats = layer_stats(model)
    total_w = sum(r["weights"] for r in stats)
    total_macs = sum(r["macs"] for r in stats)
    baseline = {
        "layer_sizes": LAYER_SIZES,
        "float_test_accuracy": best_acc,
        "total_weights": total_w,
        "total_biases": sum(r["biases"] for r in stats),
        "total_macs_per_image": total_macs,
        "int8_weight_bytes": total_w,
        "layers": stats,
        "epochs": args.epochs, "lr": args.lr, "batch_size": args.batch_size, "seed": args.seed,
    }
    (OUT_DIR / "baseline.json").write_text(json.dumps(baseline, indent=2))

    print(f"\nBest float test accuracy: {best_acc * 100:.2f}%")
    for r in stats:
        print(f"  {r['layer']}: {r['shape'][0]} x {r['shape'][1]}  "
              f"weights {r['weights']:,}  ({r['macs'] / total_macs * 100:.1f}% of MACs)")
    print(f"  total weights {total_w:,} (~{total_w / 1024:.0f} KB at int8), "
          f"MACs per image {total_macs:,}")
    print(f"Saved {OUT_DIR / 'mlp_fp32.pt'} and baseline.json")


if __name__ == "__main__":
    main()
