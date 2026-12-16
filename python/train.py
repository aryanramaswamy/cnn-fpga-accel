"""
train.py  -  Phase 1: train LeNet-5 on MNIST with normal floating-point math.

What it does:
  1. Downloads MNIST (60,000 training + 10,000 test images of digits 0-9).
  2. Builds LeNet-5 with exactly the layer shapes the hardware will use.
  3. Trains it, printing test accuracy after every epoch.
  4. Saves the trained weights to python/lenet5_float.pt.

Run from the repo root (with your venv active):
    python python/train.py
Optional:
    python python/train.py --epochs 15 --lr 0.0005
"""

import argparse
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

HERE = os.path.dirname(os.path.abspath(__file__))   # .../python
DATA_DIR = os.path.join(HERE, "data")                # MNIST download goes here
OUT_PATH = os.path.join(HERE, "lenet5_float.pt")     # trained weights go here


# ---------------------------------------------------------------------------
# The model. Shapes in comments are (channels, height, width).
# bias=True everywhere: each filter / neuron gets one extra added number.
# ---------------------------------------------------------------------------
class LeNet5(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5)     # (1,28,28) -> (6,24,24)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)    # (6,12,12) -> (16,8,8)
        self.fc1 = nn.Linear(16 * 4 * 4, 120)           # 256 -> 120
        self.fc2 = nn.Linear(120, 84)                   # 120 -> 84
        self.fc3 = nn.Linear(84, 10)                    # 84  -> 10 scores
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2)                     # halves height & width

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))   # (6,24,24) -> (6,12,12)
        x = self.pool(self.relu(self.conv2(x)))   # (16,8,8)  -> (16,4,4)
        # Flatten (16,4,4) -> 256. PyTorch order: channel first, then row,
        # then column. The hardware MUST use this same order later.
        x = torch.flatten(x, 1)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)        # 10 raw scores; the biggest one = the guess


def count_params(model):
    print("Parameters (weights + biases) per layer:")
    total = 0
    for name, p in model.named_parameters():
        print(f"  {name:14s} {str(tuple(p.shape)):18s} {p.numel():>7,}")
        total += p.numel()
    print(f"  {'TOTAL':14s} {'':18s} {total:>7,}   (= {total:,} bytes at 8 bits each)")


def get_loaders(batch_size):
    # ToTensor() turns pixels 0..255 into floats 0.0..1.0.
    # We deliberately do NOT subtract a mean or divide by a std-dev: keeping
    # inputs as simple 0..1 values makes the 8-bit hardware version easier.
    tf = transforms.ToTensor()
    train_set = datasets.MNIST(DATA_DIR, train=True, download=True, transform=tf)
    test_set = datasets.MNIST(DATA_DIR, train=False, download=True, transform=tf)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=1000, shuffle=False)
    return train_loader, test_loader


def train_one_epoch(model, loader, loss_fn, optimizer):
    model.train()
    total_loss = 0.0
    for images, labels in loader:
        optimizer.zero_grad()            # clear last step's gradients
        scores = model(images)           # forward pass: make guesses
        loss = loss_fn(scores, labels)   # how wrong were the guesses?
        loss.backward()                  # work out how to nudge each weight
        optimizer.step()                 # nudge the weights
        total_loss += loss.item() * images.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct = 0
    for images, labels in loader:
        guesses = model(images).argmax(dim=1)   # index of the biggest score
        correct += (guesses == labels).sum().item()
    return correct / len(loader.dataset)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)   # same seed -> same result every run

    model = LeNet5()
    count_params(model)

    train_loader, test_loader = get_loaders(args.batch_size)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        loss = train_one_epoch(model, train_loader, loss_fn, optimizer)
        acc = evaluate(model, test_loader)
        print(f"epoch {epoch:2d}  loss {loss:.4f}  test acc {acc*100:.2f}%  "
              f"({time.time()-t0:.0f}s)")

    # Save the final weights. (We don't pick the "best epoch" by test accuracy:
    # that would quietly tune the model to the test set.)
    torch.save(model.state_dict(), OUT_PATH)
    print(f"\nFinal test accuracy: {acc*100:.2f}%")
    print(f"Saved weights to: {OUT_PATH}")


if __name__ == "__main__":
    main()
