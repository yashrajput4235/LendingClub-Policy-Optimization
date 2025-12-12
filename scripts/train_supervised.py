"""
Train a simple MLP classifier on preprocessed LendingClub data.

Inputs: artifacts produced by scripts/preprocess.py (X_train.npy, y_train.npy, etc).
Outputs: metrics printed to stdout and a saved PyTorch model file.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score, f1_score, classification_report, precision_recall_curve


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def make_loaders(
    X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray, batch_size: int
) -> Tuple[DataLoader, DataLoader]:
    train_ds = TensorDataset(torch.from_numpy(X_train).float(), torch.from_numpy(y_train).float())
    val_ds = TensorDataset(torch.from_numpy(X_val).float(), torch.from_numpy(y_val).float())
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False),
        DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False),
    )


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    pos_weight: float,
) -> None:
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    weight = torch.tensor([pos_weight], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=weight)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            total_loss += loss.item() * xb.size(0)
        avg_loss = total_loss / len(train_loader.dataset)

        # simple val pass
        model.eval()
        with torch.no_grad():
            val_logits = []
            val_targets = []
            for xb, yb in val_loader:
                xb = xb.to(device)
                logits = model(xb)
                val_logits.append(logits.cpu())
                val_targets.append(yb)
        val_logits = torch.cat(val_logits).numpy()
        val_targets = torch.cat(val_targets).numpy()
        probs = torch.sigmoid(torch.from_numpy(val_logits)).numpy()
        val_auc = roc_auc_score(val_targets, probs)
        val_f1 = f1_score(val_targets, probs > 0.5)
        print(f"Epoch {epoch}: train_loss={avg_loss:.4f} val_auc={val_auc:.4f} val_f1={val_f1:.4f}")


def evaluate(model: nn.Module, X_test: np.ndarray, y_test: np.ndarray, device: torch.device) -> None:
    model.to(device)
    with torch.no_grad():
        logits = model(torch.from_numpy(X_test).float().to(device)).cpu().numpy()
    probs = torch.sigmoid(torch.from_numpy(logits)).numpy()
    preds = (probs > 0.5).astype(int)
    auc = roc_auc_score(y_test, probs)
    f1 = f1_score(y_test, preds)
    precisions, recalls, thresholds = precision_recall_curve(y_test, probs)
    f1_scores = 2 * precisions * recalls / (precisions + recalls + 1e-8)
    best_idx = int(f1_scores.argmax())
    best_thresh = thresholds[min(best_idx, len(thresholds) - 1)] if thresholds.size > 0 else 0.5
    best_f1 = f1_scores[best_idx]
    print("Best-threshold F1:", round(float(best_f1), 4), "at threshold", round(float(best_thresh), 4))
    print("Test AUC:", round(auc, 4))
    print("Test F1:", round(f1, 4))
    print(classification_report(y_test, preds, digits=3))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("artifacts/processed_sample"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--pos-weight", type=float, default=1.0, help="Loss pos_weight to handle imbalance")
    parser.add_argument("--out-model", type=Path, default=Path("artifacts/supervised_mlp.pt"))
    args = parser.parse_args()

    X_train = np.load(args.data_dir / "X_train.npy")
    X_test = np.load(args.data_dir / "X_test.npy")
    y_train = np.load(args.data_dir / "y_train.npy")
    y_test = np.load(args.data_dir / "y_test.npy")

    # create small validation split from training
    val_split = int(0.8 * len(X_train))
    X_tr, X_val = X_train[:val_split], X_train[val_split:]
    y_tr, y_val = y_train[:val_split], y_train[val_split:]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MLP(X_train.shape[1], hidden=args.hidden, dropout=args.dropout)
    train_loader, val_loader = make_loaders(X_tr, y_tr, X_val, y_val, args.batch_size)
    train(model, train_loader, val_loader, device, args.epochs, args.lr, args.pos_weight)

    torch.save(model.state_dict(), args.out_model)
    print(f"Saved model to {args.out_model}")
    evaluate(model, X_test, y_test, device)


if __name__ == "__main__":
    main()

