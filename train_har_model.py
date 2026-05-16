"""
SentinelFi — NTU-Fi HAR Activity Recognition Training Pipeline
================================================================
WhoFi-inspired CSI Transformer for the WHAT layer (activity classification).

Dataset: NTU-Fi_HAR (.mat files, key='CSIamp', shape=(342, 2000))
Classes: box, circle, clean, fall, run, walk
Architecture: Patch-based Transformer encoder with CLS token pooling

Usage:
    python train_har_model.py
"""

import os
import sys
import io
import time
import json
import numpy as np
import scipy.io as sio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from einops import rearrange

# Force UTF-8 on Windows
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# ─── Configuration ───────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT  = os.path.join(SCRIPT_DIR, "NTU-Fi_HAR")
TRAIN_DIR  = os.path.join(DATA_ROOT, "train_amp")
TEST_DIR   = os.path.join(DATA_ROOT, "test_amp")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "model_output")
CLASSES    = ["box", "circle", "clean", "fall", "run", "walk"]

# Hyperparameters
BATCH_SIZE   = 16
EPOCHS       = 30
LEARNING_RATE = 1e-3
WEIGHT_DECAY  = 1e-4
EMBED_DIM     = 128
N_HEADS       = 4
DEPTH         = 4
PATCH_SIZE    = 18   # 342 subcarriers / 18 = 19 patches
TIME_BINS     = 50   # downsample 2000 time steps -> 50 bins
DROPOUT       = 0.1

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ─── Dataset ─────────────────────────────────────────────────────────────────

class NTUFiHARDataset(Dataset):
    """
    Loads NTU-Fi HAR .mat files.
    Each file: CSIamp shape (342, 2000) — 342 subcarriers × 2000 time steps.
    We reshape to (TIME_BINS, 342) by averaging time steps into bins,
    giving the Transformer a (T, S) sequence.
    """

    def __init__(self, split_dir, classes, time_bins=TIME_BINS):
        self.samples = []
        self.labels  = []
        self.time_bins = time_bins

        for label_idx, cls_name in enumerate(classes):
            cls_dir = os.path.join(split_dir, cls_name)
            if not os.path.isdir(cls_dir):
                print(f"  [WARN] Missing class dir: {cls_dir}")
                continue

            mat_files = sorted([f for f in os.listdir(cls_dir) if f.endswith(".mat")])
            for fname in mat_files:
                fpath = os.path.join(cls_dir, fname)
                try:
                    mat = sio.loadmat(fpath)
                    csi = mat["CSIamp"].astype(np.float32)  # (342, 2000)
                    self.samples.append(csi)
                    self.labels.append(label_idx)
                except Exception as e:
                    print(f"  [WARN] Failed to load {fpath}: {e}")

        print(f"  Loaded {len(self.samples)} samples across {len(classes)} classes from {split_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        csi = self.samples[idx]  # (342, 2000)
        S, T_raw = csi.shape

        # Downsample time: reshape (342, 2000) -> (342, time_bins, bin_size) -> mean -> (342, time_bins)
        bin_size = T_raw // self.time_bins
        T_trunc  = bin_size * self.time_bins
        csi_trunc = csi[:, :T_trunc]  # (342, T_trunc)
        csi_binned = csi_trunc.reshape(S, self.time_bins, bin_size).mean(axis=2)  # (342, time_bins)

        # Transpose to (time_bins, 342) — sequence of subcarrier vectors
        csi_seq = csi_binned.T  # (time_bins, 342)

        # Per-sample normalization (zero mean, unit variance)
        mean = csi_seq.mean()
        std  = csi_seq.std() + 1e-8
        csi_seq = (csi_seq - mean) / std

        x = torch.tensor(csi_seq, dtype=torch.float32)
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y


# ─── Transformer Model ──────────────────────────────────────────────────────

class CSITransformerEncoder(nn.Module):
    """
    WhoFi-inspired Transformer for CSI-based activity recognition.

    Input: (B, T, S) where T=time_bins, S=342 subcarriers.
    Each time step's subcarriers are split into patches -> tokens.
    Multi-head self-attention across patches, then CLS pooling.
    """

    def __init__(self, n_subcarriers=342, time_bins=TIME_BINS, patch_size=PATCH_SIZE,
                 embed_dim=EMBED_DIM, depth=DEPTH, n_heads=N_HEADS,
                 num_classes=6, dropout=DROPOUT):
        super().__init__()

        self.patch_size = patch_size
        self.n_patches  = n_subcarriers // patch_size  # 342 / 18 = 19
        self.embed_dim  = embed_dim

        # Token dim: each patch covers time_bins × patch_size values
        # But we process per-timestep: flatten time into patch tokens
        # Alternative: treat (T, S) as sequence, patch along S dimension
        token_dim = time_bins * patch_size  # each patch token = all time steps for that subcarrier chunk

        self.patch_embed = nn.Sequential(
            nn.Linear(token_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )

        # CLS token + learnable positional encoding
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.pos_embed = nn.Parameter(torch.randn(1, self.n_patches + 1, embed_dim) * 0.02)
        self.pos_drop  = nn.Dropout(dropout)

        # Transformer encoder blocks
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=n_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)

        # Classification head
        self.head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, num_classes),
        )

    def forward(self, x):
        """
        x: (B, T, S) — batch, time_bins, subcarriers (342)
        """
        B, T, S = x.shape

        # Reshape: split subcarriers into patches
        # (B, T, S) -> (B, T, n_patches, patch_size) -> (B, n_patches, T * patch_size)
        x = x.reshape(B, T, self.n_patches, self.patch_size)
        x = x.permute(0, 2, 1, 3)           # (B, n_patches, T, patch_size)
        x = x.reshape(B, self.n_patches, -1) # (B, n_patches, T * patch_size)

        # Embed patches
        x = self.patch_embed(x)  # (B, n_patches, embed_dim)

        # Prepend CLS token
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)  # (B, n_patches + 1, embed_dim)

        # Add positional encoding
        x = x + self.pos_embed
        x = self.pos_drop(x)

        # Transformer
        x = self.transformer(x)
        x = self.norm(x)

        # CLS token output -> classification
        cls_out = x[:, 0]
        return self.head(cls_out)

    def get_embedding(self, x):
        """Returns L2-normalized RF embedding for identity/retrieval tasks."""
        B, T, S = x.shape
        x = x.reshape(B, T, self.n_patches, self.patch_size)
        x = x.permute(0, 2, 1, 3).reshape(B, self.n_patches, -1)
        x = self.patch_embed(x)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos_embed
        x = self.transformer(x)
        x = self.norm(x)
        emb = x[:, 0]
        return nn.functional.normalize(emb, dim=-1)


# ─── Training ───────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += y.size(0)

    return total_loss / total, correct / total * 100


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)

        total_loss += loss.item() * y.size(0)
        preds = logits.argmax(1)
        correct += (preds == y).sum().item()
        total += y.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y.cpu().numpy())

    return total_loss / total, correct / total * 100, np.array(all_preds), np.array(all_labels)


def plot_training_history(history, save_path):
    """Plot loss and accuracy curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(history["train_loss"], label="Train Loss", linewidth=2, color="#4361ee")
    ax1.plot(history["test_loss"],  label="Test Loss",  linewidth=2, color="#f72585")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss Curves")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(history["train_acc"], label="Train Acc", linewidth=2, color="#4361ee")
    ax2.plot(history["test_acc"],  label="Test Acc",  linewidth=2, color="#f72585")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("Accuracy Curves")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Training curves saved to {save_path}")


def plot_confusion_matrix(labels, preds, classes, save_path):
    """Plot confusion matrix heatmap."""
    n = len(classes)
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(labels, preds):
        cm[t][p] += 1

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax, shrink=0.8)

    ax.set(xticks=range(n), yticks=range(n),
           xticklabels=classes, yticklabels=classes,
           ylabel="True Label", xlabel="Predicted Label",
           title="Confusion Matrix")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    # Annotate cells
    thresh = cm.max() / 2.0
    for i in range(n):
        for j in range(n):
            ax.text(j, i, str(cm[i, j]),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=12, fontweight="bold")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Confusion matrix saved to {save_path}")


def per_class_accuracy(labels, preds, classes):
    """Print per-class accuracy breakdown."""
    print("\n  Per-Class Accuracy:")
    print(f"  {'Class':<10s}  {'Correct':>8s}  {'Total':>6s}  {'Acc':>7s}")
    print(f"  {'─'*10}  {'─'*8}  {'─'*6}  {'─'*7}")
    for i, cls in enumerate(classes):
        mask = labels == i
        total = mask.sum()
        correct = (preds[mask] == i).sum() if total > 0 else 0
        acc = correct / total * 100 if total > 0 else 0
        print(f"  {cls:<10s}  {correct:>8d}  {total:>6d}  {acc:>6.1f}%")


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    print("+" + "=" * 63 + "+")
    print("|   SentinelFi — CSI Transformer HAR Training Pipeline        |")
    print("+" + "=" * 63 + "+")
    print(f"  Device     : {DEVICE}")
    print(f"  Data root  : {DATA_ROOT}")
    print(f"  Epochs     : {EPOCHS}")
    print(f"  Batch size : {BATCH_SIZE}")
    print(f"  Embed dim  : {EMBED_DIM}")
    print(f"  Depth      : {DEPTH}")
    print(f"  Patch size : {PATCH_SIZE}")
    print(f"  Time bins  : {TIME_BINS}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── Load data ────────────────────────────────────────────────────────
    print("\n[1/4] Loading datasets...")
    train_dataset = NTUFiHARDataset(TRAIN_DIR, CLASSES)
    test_dataset  = NTUFiHARDataset(TEST_DIR,  CLASSES)

    # Quick shape check
    sample_x, sample_y = train_dataset[0]
    print(f"  Sample shape: {sample_x.shape}  (expected: [{TIME_BINS}, 342])")
    print(f"  Sample label: {sample_y.item()} ({CLASSES[sample_y.item()]})")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0, pin_memory=False)
    test_loader  = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=0, pin_memory=False)

    # ── Build model ──────────────────────────────────────────────────────
    print("\n[2/4] Building CSI Transformer...")
    model = CSITransformerEncoder(
        n_subcarriers=342,
        time_bins=TIME_BINS,
        patch_size=PATCH_SIZE,
        embed_dim=EMBED_DIM,
        depth=DEPTH,
        n_heads=N_HEADS,
        num_classes=len(CLASSES),
        dropout=DROPOUT,
    ).to(DEVICE)

    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total parameters     : {n_params:,}")
    print(f"  Trainable parameters : {n_trainable:,}")

    # ── Train ────────────────────────────────────────────────────────────
    print("\n[3/4] Training...")
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    history = {"train_loss": [], "test_loss": [], "train_acc": [], "test_acc": []}
    best_acc = 0.0
    start_time = time.time()

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
        test_loss, test_acc, preds, labels = evaluate(model, test_loader, criterion, DEVICE)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["test_loss"].append(test_loss)
        history["train_acc"].append(train_acc)
        history["test_acc"].append(test_acc)

        elapsed = time.time() - t0
        lr_now = optimizer.param_groups[0]["lr"]

        marker = ""
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "best_har_model.pth"))
            marker = " *BEST*"

        print(f"  Epoch {epoch:02d}/{EPOCHS} | "
              f"Loss: {train_loss:.4f}/{test_loss:.4f} | "
              f"Acc: {train_acc:.1f}%/{test_acc:.1f}% | "
              f"LR: {lr_now:.2e} | "
              f"{elapsed:.1f}s{marker}")

    total_time = time.time() - start_time
    print(f"\n  Training complete in {total_time:.0f}s")
    print(f"  Best test accuracy: {best_acc:.2f}%")

    # ── Evaluate & save ──────────────────────────────────────────────────
    print("\n[4/4] Final evaluation & saving...")

    # Load best model for final eval
    model.load_state_dict(torch.load(os.path.join(OUTPUT_DIR, "best_har_model.pth"),
                                     weights_only=True))
    _, final_acc, final_preds, final_labels = evaluate(model, test_loader, criterion, DEVICE)
    print(f"  Final test accuracy (best checkpoint): {final_acc:.2f}%")

    per_class_accuracy(final_labels, final_preds, CLASSES)

    # Save plots
    plot_training_history(history, os.path.join(OUTPUT_DIR, "training_curves.png"))
    plot_confusion_matrix(final_labels, final_preds, CLASSES,
                          os.path.join(OUTPUT_DIR, "confusion_matrix.png"))

    # Save final model + config
    torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "final_har_model.pth"))

    config = {
        "model": "CSITransformerEncoder",
        "task": "HAR (WHAT layer)",
        "dataset": "NTU-Fi_HAR",
        "classes": CLASSES,
        "n_subcarriers": 342,
        "time_bins": TIME_BINS,
        "patch_size": PATCH_SIZE,
        "embed_dim": EMBED_DIM,
        "depth": DEPTH,
        "n_heads": N_HEADS,
        "dropout": DROPOUT,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "best_test_accuracy": best_acc,
        "final_test_accuracy": final_acc,
        "total_train_samples": len(train_dataset),
        "total_test_samples": len(test_dataset),
        "device": DEVICE,
        "training_time_seconds": total_time,
    }
    with open(os.path.join(OUTPUT_DIR, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    print(f"\n  All outputs saved to: {OUTPUT_DIR}")
    print("=" * 65)
    print("DONE")
    print("=" * 65)


if __name__ == "__main__":
    main()
