import argparse
import csv
import random
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from har.data import CLASSES, get_splits
from har.model import HarCNN


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def augment(x):
    scale = 1 + 0.1 * torch.randn(x.size(0), x.size(1), 1, device=x.device)
    return x * scale + 0.02 * torch.randn_like(x)


def make_loader(split, batch_size, shuffle):
    X, y = split
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds, targets = [], []
    for x, y in loader:
        preds.append(model(x.to(device)).argmax(1).cpu())
        targets.append(y)
    return torch.cat(targets).numpy(), torch.cat(preds).numpy()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="default")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--dropout", type=int, default=0.3)
    p.add_argument("--window", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--augment", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    seed = set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    (train, val, _), mean, std = get_splits(args.window, args.window // 2)
    train_dl = make_loader(train, args.batch_size, shuffle=True)
    train_eval_dl = make_loader(train, 256, shuffle=False)
    val_dl = make_loader(val, 256, shuffle=False)

    model = HarCNN(len(CLASSES), args.width, args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    loss_fn = nn.CrossEntropyLoss()

    Path("runs").mkdir(exist_ok=True)
    best_f1, best_train_f1, bad_epochs = 0.0, 0.0, 0
    train_hist, val_hist = [], []

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            if args.augment:
                x = augment(x)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)

        y_true, y_pred = predict(model, train_eval_dl, device)
        train_f1 = f1_score(y_true, y_pred, average="macro")
        y_true, y_pred = predict(model, val_dl, device)
        f1 = f1_score(y_true, y_pred, average="macro")
        print(
            f"epoch {epoch:2d} loss {total/len(train[1]):.4f} "
            f"train F1 {train_f1:.4} val F1 {f1:.4f}"
        )

        train_hist.append(train_f1)
        val_hist.append(f1)

        if f1 > best_f1:
            best_f1, best_train_f1, bad_epochs = f1, train_f1, 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "mean": torch.from_numpy(mean),
                    "std": torch.from_numpy(std),
                    "args": vars(args),
                    "classes": CLASSES,
                },
                f"runs/{args.name}.pt",
            )
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:  # early stopping
                break

    epochs = range(1, len(val_hist) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_hist, marker="o", label="train")
    plt.plot(epochs, val_hist, marker="o", label="validation")
    plt.xlabel("Epoch")
    plt.ylabel("Macro F1")
    plt.title(f"Learning curve: {args.name}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"runs/{args.name}_curve.png", dpi=150)
    plt.close()

    log = Path("runs/results.csv")
    is_new = not log.exists()
    with log.open("a", newline="") as f:
        w = csv.writer(f)
        if is_new:
            w.writerow(
                [
                    "name",
                    "lr",
                    "width",
                    "dropout",
                    "window",
                    "augment",
                    "seed",
                    "train_f1",
                    "val_f1",
                ]
            )
        w.writerow(
            [
                args.name,
                args.lr,
                args.width,
                args.dropout,
                args.window,
                args.augment,
                args.seed,
                f"{best_train_f1:.4}",
                f"{best_f1:.4}",
            ]
        )
    print(f"best train macro F1: {best_train_f1:.4f}")
    print(f"best val macro F1: {best_f1:.4f}")


if __name__ == "__main__":
    main()
