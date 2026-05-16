"""
SentinelFi — NTU-Fi HumanID Person Identification Training Pipeline
=====================================================================
WhoFi-inspired CSI Transformer for the WHO layer (person identification).

Dataset: NTU-Fi-HumanID (.mat files, key='CSIamp', shape=(342, 2000))
Classes: 14 person IDs (001–013, 015)
Architecture: Patch-based Transformer encoder with CLS token pooling
              + ArcFace-enhanced classification head

Usage:
    python train_humanid_model.py
"""

import os
import sys
import io
import time
import json
import math
import numpy as np
import scipy.io as sio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from einops import rearrange

# Force UTF-8 on Windows
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# ─── Configuration ───────────────────────────────────────────────────────────
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT    = os.path.join(SCRIPT_DIR, "..", "NTU-Fi-HumanID", "NTU-Fi-HumanID")
TRAIN_DIR    = os.path.join(DATA_ROOT, "train_amp")
TEST_DIR     = os.path.join(DATA_ROOT, "test_amp")
OUTPUT_DIR   = os.path.join(SCRIPT_DIR, "model_output")

# Hyperparameters — tuned for small dataset (294 train samples)
BATCH_SIZE    = 8         # smaller batch for tiny dataset
EPOCHS        = 60        # more epochs since dataset is small
LEARNING_RATE = 5e-4      # slightly lower LR for stability
WEIGHT_DECAY  = 5e-4      # stronger regularization
EMBED_DIM     = 128
N_HEADS       = 4
DEPTH         = 4
PATCH_SIZE    = 18        # 342 / 18 = 19 patches
TIME_BINS     = 50        # downsample 2000 time steps -> 50 bins
DROPOUT       = 0.2       # higher dropout for small dataset
LABEL_SMOOTH  = 0.1       # label smoothing for regularization

# ArcFace parameters
USE_ARCFACE   = True
ARCFACE_S     = 30.0      # scale
ARCFACE_M     = 0.3       # margin

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ─── Dataset ─────────────────────────────────────────────────────────────────

class NTUFiHumanIDDataset(Dataset):
    """
    Loads NTU-Fi HumanID .mat files for person identification.
    Each file: CSIamp shape (342, 2000) — 342 subcarriers × 2000 time steps.
    Applies time-domain augmentation during training.
    """

    def __init__(self, split_dir, time_bins=TIME_BINS, augment=False):
        self.samples = []
        self.labels  = []
        self.time_bins = time_bins
        self.augment = augment

        # Auto-discover person ID folders
        if not os.path.isdir(split_dir):
            raise FileNotFoundError(f"Split directory not found: {split_dir}")

        self.class_names = sorted([
            d for d in os.listdir(split_dir)
            if os.path.isdir(os.path.join(split_dir, d))
        ])

        for label_idx, cls_name in enumerate(self.class_names):
            cls_dir = os.path.join(split_dir, cls_name)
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

        print(f"  Loaded {len(self.samples)} samples across "
              f"{len(self.class_names)} persons from {split_dir}")

    def __len__(self):
        return len(self.samples)

    def _augment_csi(self, csi):
        """Apply data augmentation to CSI amplitude matrix."""
        S, T_raw = csi.shape

        # 1. Random time shift (circular)
        if np.random.rand() < 0.5:
            shift = np.random.randint(-100, 100)
            csi = np.roll(csi, shift, axis=1)

        # 2. Gaussian noise injection
        if np.random.rand() < 0.5:
            noise_std = np.std(csi) * 0.02
            csi = csi + np.random.randn(*csi.shape).astype(np.float32) * noise_std

        # 3. Random subcarrier masking (dropout a few subcarriers)
        if np.random.rand() < 0.3:
            n_mask = np.random.randint(1, 15)
            mask_idx = np.random.choice(S, n_mask, replace=False)
            csi[mask_idx, :] = 0.0

        # 4. Time scaling (slight speed variation)
        if np.random.rand() < 0.3:
            scale = np.random.uniform(0.9, 1.1)
            new_T = int(T_raw * scale)
            indices = np.linspace(0, T_raw - 1, new_T).astype(int)
            indices = np.clip(indices, 0, T_raw - 1)
            csi_scaled = csi[:, indices]
            # Pad or crop back to original size
            if new_T >= T_raw:
                csi = csi_scaled[:, :T_raw]
            else:
                csi = np.zeros_like(csi)
                csi[:, :new_T] = csi_scaled

        return csi

    def __getitem__(self, idx):
        csi = self.samples[idx].copy()  # (342, 2000)

        if self.augment:
            csi = self._augment_csi(csi)

        S, T_raw = csi.shape

        # Downsample time: (342, 2000) -> (342, time_bins)
        bin_size = T_raw // self.time_bins
        T_trunc  = bin_size * self.time_bins
        csi_trunc = csi[:, :T_trunc]
        csi_binned = csi_trunc.reshape(S, self.time_bins, bin_size).mean(axis=2)

        # Transpose to (time_bins, 342)
        csi_seq = csi_binned.T

        # Per-sample normalization
        mean = csi_seq.mean()
        std  = csi_seq.std() + 1e-8
        csi_seq = (csi_seq - mean) / std

        x = torch.tensor(csi_seq, dtype=torch.float32)
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y


# ─── ArcFace Loss ────────────────────────────────────────────────────────────

class ArcFaceHead(nn.Module):
    """
    ArcFace angular margin classification head.
    Produces more discriminative embeddings by enforcing angular separation
    between identity classes — critical for person re-identification.
    """

    def __init__(self, embed_dim, num_classes, s=ARCFACE_S, m=ARCFACE_M):
        super().__init__()
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.FloatTensor(num_classes, embed_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, embeddings, labels=None):
        # L2 normalize both embeddings and weights
        normed_emb = F.normalize(embeddings, dim=1)
        normed_w   = F.normalize(self.weight, dim=1)

        # Cosine similarity
        cosine = F.linear(normed_emb, normed_w)  # (B, num_classes)

        if labels is not None and self.training:
            # Add angular margin to target class
            theta  = torch.acos(torch.clamp(cosine, -1.0 + 1e-7, 1.0 - 1e-7))
            target_logits = torch.cos(theta + self.m)

            one_hot = F.one_hot(labels, num_classes=cosine.size(1)).float()
            output  = cosine * (1 - one_hot) + target_logits * one_hot
            output  = output * self.s
        else:
            output = cosine * self.s

        return output


# ─── Transformer Model ──────────────────────────────────────────────────────

class CSIPersonTransformer(nn.Module):
    """
    WhoFi-inspired Transformer for person identification (WHO layer).

    Shares the same patch-based Transformer backbone as the HAR model,
    but uses an ArcFace head for angular-margin identity separation
    and exposes embedding extraction for downstream matching.
    """

    def __init__(self, n_subcarriers=342, time_bins=TIME_BINS, patch_size=PATCH_SIZE,
                 embed_dim=EMBED_DIM, depth=DEPTH, n_heads=N_HEADS,
                 num_classes=14, dropout=DROPOUT, use_arcface=USE_ARCFACE):
        super().__init__()

        self.patch_size  = patch_size
        self.n_patches   = n_subcarriers // patch_size  # 19
        self.embed_dim   = embed_dim
        self.use_arcface = use_arcface

        token_dim = time_bins * patch_size

        self.patch_embed = nn.Sequential(
            nn.Linear(token_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )

        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.pos_embed = nn.Parameter(torch.randn(1, self.n_patches + 1, embed_dim) * 0.02)
        self.pos_drop  = nn.Dropout(dropout)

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

        # Embedding projection (for identity matching downstream)
        self.embed_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

        # Classification head
        if use_arcface:
            self.head = ArcFaceHead(embed_dim, num_classes)
        else:
            self.head = nn.Sequential(
                nn.Linear(embed_dim, embed_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(embed_dim, num_classes),
            )

    def _encode(self, x):
        """Shared encoder: input (B, T, S) -> CLS embedding (B, embed_dim)."""
        B, T, S = x.shape

        x = x.reshape(B, T, self.n_patches, self.patch_size)
        x = x.permute(0, 2, 1, 3)
        x = x.reshape(B, self.n_patches, -1)

        x = self.patch_embed(x)

        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        x = self.transformer(x)
        x = self.norm(x)

        return x[:, 0]  # CLS token

    def forward(self, x, labels=None):
        cls_out = self._encode(x)
        embedding = self.embed_proj(cls_out)

        if self.use_arcface:
            logits = self.head(embedding, labels)
        else:
            logits = self.head(embedding)

        return logits

    def get_embedding(self, x):
        """Returns L2-normalized RF identity embedding for matching."""
        cls_out = self._encode(x)
        embedding = self.embed_proj(cls_out)
        return F.normalize(embedding, dim=-1)


# ─── Training ───────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, device, use_arcface):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()

        if use_arcface:
            logits = model(x, labels=y)
        else:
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
        logits = model(x)  # no labels in eval (no margin applied)
        loss = criterion(logits, y)

        total_loss += loss.item() * y.size(0)
        preds = logits.argmax(1)
        correct += (preds == y).sum().item()
        total += y.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y.cpu().numpy())

    return total_loss / total, correct / total * 100, np.array(all_preds), np.array(all_labels)


@torch.no_grad()
def compute_embedding_similarity(model, loader, device, class_names):
    """Compute pairwise cosine similarity between class centroids."""
    model.eval()
    embeddings_per_class = {i: [] for i in range(len(class_names))}

    for x, y in loader:
        x = x.to(device)
        emb = model.get_embedding(x)
        for i in range(len(y)):
            embeddings_per_class[y[i].item()].append(emb[i].cpu().numpy())

    centroids = []
    for i in range(len(class_names)):
        if embeddings_per_class[i]:
            centroid = np.mean(embeddings_per_class[i], axis=0)
            centroid = centroid / (np.linalg.norm(centroid) + 1e-8)
            centroids.append(centroid)

    centroids = np.array(centroids)
    sim_matrix = centroids @ centroids.T
    return sim_matrix


def plot_training_history(history, save_path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(history["train_loss"], label="Train Loss", linewidth=2, color="#7209b7")
    ax1.plot(history["test_loss"],  label="Test Loss",  linewidth=2, color="#f72585")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss Curves — WHO Layer (Person ID)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(history["train_acc"], label="Train Acc", linewidth=2, color="#7209b7")
    ax2.plot(history["test_acc"],  label="Test Acc",  linewidth=2, color="#f72585")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("Accuracy Curves — WHO Layer (Person ID)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Training curves saved to {save_path}")


def plot_confusion_matrix(labels, preds, classes, save_path):
    n = len(classes)
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(labels, preds):
        cm[t][p] += 1

    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(cm, interpolation="nearest", cmap="Purples")
    ax.figure.colorbar(im, ax=ax, shrink=0.8)

    ax.set(xticks=range(n), yticks=range(n),
           xticklabels=classes, yticklabels=classes,
           ylabel="True Person", xlabel="Predicted Person",
           title="Confusion Matrix — Person Identification")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    thresh = cm.max() / 2.0
    for i in range(n):
        for j in range(n):
            ax.text(j, i, str(cm[i, j]),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=10, fontweight="bold")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Confusion matrix saved to {save_path}")


def plot_embedding_similarity(sim_matrix, class_names, save_path):
    """Plot pairwise cosine similarity heatmap between person embeddings."""
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(sim_matrix, cmap="RdYlGn_r", vmin=-0.2, vmax=1.0)
    ax.figure.colorbar(im, ax=ax, shrink=0.8, label="Cosine Similarity")

    n = len(class_names)
    ax.set(xticks=range(n), yticks=range(n),
           xticklabels=class_names, yticklabels=class_names,
           title="Person Embedding Similarity (Lower off-diagonal = Better)")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{sim_matrix[i, j]:.2f}",
                    ha="center", va="center", fontsize=8,
                    color="white" if sim_matrix[i, j] > 0.5 else "black")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Embedding similarity saved to {save_path}")


def per_class_accuracy(labels, preds, classes):
    print("\n  Per-Person Accuracy:")
    print(f"  {'Person':<10s}  {'Correct':>8s}  {'Total':>6s}  {'Acc':>7s}")
    print(f"  {'─'*10}  {'─'*8}  {'─'*6}  {'─'*7}")
    for i, cls in enumerate(classes):
        mask = labels == i
        total_c = mask.sum()
        correct = (preds[mask] == i).sum() if total_c > 0 else 0
        acc = correct / total_c * 100 if total_c > 0 else 0
        print(f"  {cls:<10s}  {correct:>8d}  {total_c:>6d}  {acc:>6.1f}%")


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    print("+" + "=" * 63 + "+")
    print("|  SentinelFi — CSI Transformer WHO Layer (Person ID)         |")
    print("+" + "=" * 63 + "+")
    print(f"  Device       : {DEVICE}")
    print(f"  Data root    : {DATA_ROOT}")
    print(f"  Epochs       : {EPOCHS}")
    print(f"  Batch size   : {BATCH_SIZE}")
    print(f"  ArcFace      : {USE_ARCFACE} (s={ARCFACE_S}, m={ARCFACE_M})")
    print(f"  Label smooth : {LABEL_SMOOTH}")
    print(f"  Dropout      : {DROPOUT}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── Load data ────────────────────────────────────────────────────────
    print("\n[1/5] Loading datasets...")
    train_dataset = NTUFiHumanIDDataset(TRAIN_DIR, augment=True)
    test_dataset  = NTUFiHumanIDDataset(TEST_DIR,  augment=False)

    class_names = train_dataset.class_names
    num_classes = len(class_names)

    sample_x, sample_y = train_dataset[0]
    print(f"  Sample shape : {sample_x.shape}  (expected: [{TIME_BINS}, 342])")
    print(f"  Sample label : {sample_y.item()} (Person {class_names[sample_y.item()]})")
    print(f"  Num persons  : {num_classes}")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0, pin_memory=False, drop_last=True)
    test_loader  = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=0, pin_memory=False)

    # ── Build model ──────────────────────────────────────────────────────
    print("\n[2/5] Building CSI Person Transformer...")
    model = CSIPersonTransformer(
        n_subcarriers=342,
        time_bins=TIME_BINS,
        patch_size=PATCH_SIZE,
        embed_dim=EMBED_DIM,
        depth=DEPTH,
        n_heads=N_HEADS,
        num_classes=num_classes,
        dropout=DROPOUT,
        use_arcface=USE_ARCFACE,
    ).to(DEVICE)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters     : {n_params:,}")

    # ── Train ────────────────────────────────────────────────────────────
    print("\n[3/5] Training...")
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTH)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=15, T_mult=2, eta_min=1e-6
    )

    history = {"train_loss": [], "test_loss": [], "train_acc": [], "test_acc": []}
    best_acc = 0.0
    start_time = time.time()

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, DEVICE, USE_ARCFACE
        )
        test_loss, test_acc, preds, labels = evaluate(
            model, test_loader, criterion, DEVICE
        )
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
            torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "best_whofi_model.pth"))
            marker = " *BEST*"

        print(f"  Epoch {epoch:02d}/{EPOCHS} | "
              f"Loss: {train_loss:.4f}/{test_loss:.4f} | "
              f"Acc: {train_acc:.1f}%/{test_acc:.1f}% | "
              f"LR: {lr_now:.2e} | "
              f"{elapsed:.1f}s{marker}")

    total_time = time.time() - start_time
    print(f"\n  Training complete in {total_time:.0f}s")
    print(f"  Best test accuracy: {best_acc:.2f}%")

    # ── Final evaluation ─────────────────────────────────────────────────
    print("\n[4/5] Final evaluation...")

    model.load_state_dict(torch.load(os.path.join(OUTPUT_DIR, "best_whofi_model.pth"),
                                     weights_only=True))
    _, final_acc, final_preds, final_labels = evaluate(
        model, test_loader, criterion, DEVICE
    )
    print(f"  Final test accuracy (best checkpoint): {final_acc:.2f}%")
    per_class_accuracy(final_labels, final_preds, class_names)

    # ── Save outputs ─────────────────────────────────────────────────────
    print("\n[5/5] Saving outputs...")

    plot_training_history(history,
                          os.path.join(OUTPUT_DIR, "whofi_training_curves.png"))
    plot_confusion_matrix(final_labels, final_preds, class_names,
                          os.path.join(OUTPUT_DIR, "whofi_confusion_matrix.png"))

    # Embedding similarity analysis
    sim_matrix = compute_embedding_similarity(model, test_loader, DEVICE, class_names)
    plot_embedding_similarity(sim_matrix, class_names,
                              os.path.join(OUTPUT_DIR, "whofi_embedding_similarity.png"))

    # Compute inter/intra class similarity stats
    n = len(class_names)
    diag_vals = np.diag(sim_matrix)
    off_diag  = sim_matrix[np.triu_indices(n, k=1)]
    print(f"\n  Embedding Analysis:")
    print(f"    Intra-class similarity (diagonal mean) : {diag_vals.mean():.4f}")
    print(f"    Inter-class similarity (off-diag mean) : {off_diag.mean():.4f}")
    print(f"    Separation gap                         : {diag_vals.mean() - off_diag.mean():.4f}")

    # Save final model + config
    torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "final_whofi_model.pth"))

    config = {
        "model": "CSIPersonTransformer",
        "task": "WHO layer (Person Identification)",
        "dataset": "NTU-Fi-HumanID",
        "classes": class_names,
        "num_classes": num_classes,
        "n_subcarriers": 342,
        "time_bins": TIME_BINS,
        "patch_size": PATCH_SIZE,
        "embed_dim": EMBED_DIM,
        "depth": DEPTH,
        "n_heads": N_HEADS,
        "dropout": DROPOUT,
        "use_arcface": USE_ARCFACE,
        "arcface_s": ARCFACE_S,
        "arcface_m": ARCFACE_M,
        "label_smoothing": LABEL_SMOOTH,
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
    with open(os.path.join(OUTPUT_DIR, "whofi_config.json"), "w") as f:
        json.dump(config, f, indent=2)

    print(f"\n  All outputs saved to: {OUTPUT_DIR}")
    print("=" * 65)
    print("DONE")
    print("=" * 65)


if __name__ == "__main__":
    main()
