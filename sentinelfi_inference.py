"""
SentinelFi — Combined WHO + WHAT Inference Pipeline
=====================================================
Unified inference engine that simultaneously identifies WHO a person is
and WHAT activity they are performing from WiFi CSI signals.

Usage:
    python sentinelfi_inference.py                    # demo on test samples
    python sentinelfi_inference.py --sample path.mat  # single file inference
"""

import os, sys, io, argparse, json, time
import numpy as np
import scipy.io as sio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# ─── Paths ───────────────────────────────────────────────────────────────────
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR   = os.path.join(SCRIPT_DIR, "model_output")
HAR_DATA    = os.path.join(SCRIPT_DIR, "NTU-Fi_HAR", "test_amp")
HUMANID_DATA = os.path.join(SCRIPT_DIR, "..", "NTU-Fi-HumanID", "NTU-Fi-HumanID", "test_amp")
OUTPUT_DIR  = os.path.join(SCRIPT_DIR, "inference_output")

ACTIVITY_CLASSES = ["box", "circle", "clean", "fall", "run", "walk"]
PERSON_CLASSES   = ["001","002","003","004","005","006","007","008","009","010","011","012","013","015"]

# Model config (must match training)
TIME_BINS  = 50
PATCH_SIZE = 18
EMBED_DIM  = 128
DEPTH      = 4
N_HEADS    = 4
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"


# ─── Model Definitions (imported inline to keep single-file) ─────────────────

class CSITransformerEncoder(nn.Module):
    """WHAT layer — Activity Recognition model."""
    def __init__(self, n_subcarriers=342, time_bins=50, patch_size=18,
                 embed_dim=128, depth=4, n_heads=4, num_classes=6, dropout=0.1):
        super().__init__()
        self.patch_size, self.n_patches = patch_size, n_subcarriers // patch_size
        self.embed_dim = embed_dim
        token_dim = time_bins * patch_size
        self.patch_embed = nn.Sequential(nn.Linear(token_dim, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.pos_embed = nn.Parameter(torch.randn(1, self.n_patches + 1, embed_dim) * 0.02)
        self.pos_drop = nn.Dropout(dropout)
        enc = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=n_heads, dim_feedforward=embed_dim*4,
                                         dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(enc, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(embed_dim, num_classes))

    def _encode(self, x):
        B, T, S = x.shape
        x = x.reshape(B, T, self.n_patches, self.patch_size).permute(0,2,1,3).reshape(B, self.n_patches, -1)
        x = self.patch_embed(x)
        x = torch.cat([self.cls_token.expand(B,-1,-1), x], dim=1) + self.pos_embed
        return self.norm(self.transformer(self.pos_drop(x)))[:, 0]

    def forward(self, x): return self.head(self._encode(x))
    def get_embedding(self, x): return F.normalize(self._encode(x), dim=-1)


class ArcFaceHead(nn.Module):
    def __init__(self, embed_dim, num_classes, s=30.0, m=0.3):
        super().__init__()
        self.s, self.m = s, m
        self.weight = nn.Parameter(torch.FloatTensor(num_classes, embed_dim))
        nn.init.xavier_uniform_(self.weight)
    def forward(self, embeddings, labels=None):
        cosine = F.linear(F.normalize(embeddings, dim=1), F.normalize(self.weight, dim=1))
        if labels is not None and self.training:
            theta = torch.acos(torch.clamp(cosine, -1+1e-7, 1-1e-7))
            one_hot = F.one_hot(labels, cosine.size(1)).float()
            cosine = cosine * (1-one_hot) + torch.cos(theta+self.m) * one_hot
        return cosine * self.s


class CSIPersonTransformer(nn.Module):
    """WHO layer — Person Identification model."""
    def __init__(self, n_subcarriers=342, time_bins=50, patch_size=18,
                 embed_dim=128, depth=4, n_heads=4, num_classes=14, dropout=0.2):
        super().__init__()
        self.patch_size, self.n_patches = patch_size, n_subcarriers // patch_size
        self.embed_dim = embed_dim
        token_dim = time_bins * patch_size
        self.patch_embed = nn.Sequential(nn.Linear(token_dim, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.pos_embed = nn.Parameter(torch.randn(1, self.n_patches + 1, embed_dim) * 0.02)
        self.pos_drop = nn.Dropout(dropout)
        enc = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=n_heads, dim_feedforward=embed_dim*4,
                                         dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(enc, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)
        self.embed_proj = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.GELU(), nn.Linear(embed_dim, embed_dim))
        self.head = ArcFaceHead(embed_dim, num_classes)

    def _encode(self, x):
        B, T, S = x.shape
        x = x.reshape(B, T, self.n_patches, self.patch_size).permute(0,2,1,3).reshape(B, self.n_patches, -1)
        x = self.patch_embed(x)
        x = torch.cat([self.cls_token.expand(B,-1,-1), x], dim=1) + self.pos_embed
        return self.norm(self.transformer(self.pos_drop(x)))[:, 0]

    def forward(self, x, labels=None): return self.head(self.embed_proj(self._encode(x)), labels)
    def get_embedding(self, x): return F.normalize(self.embed_proj(self._encode(x)), dim=-1)


# ─── CSI Preprocessing ──────────────────────────────────────────────────────

def preprocess_csi(csi_raw, time_bins=TIME_BINS):
    """Preprocess raw CSI amplitude (342, 2000) -> normalized (1, time_bins, 342) tensor."""
    S, T_raw = csi_raw.shape
    bin_size = T_raw // time_bins
    csi = csi_raw[:, :bin_size * time_bins].reshape(S, time_bins, bin_size).mean(axis=2).T
    mean, std = csi.mean(), csi.std() + 1e-8
    csi = (csi - mean) / std
    return torch.tensor(csi, dtype=torch.float32).unsqueeze(0)


def load_csi_file(filepath):
    """Load a single .mat CSI file."""
    mat = sio.loadmat(filepath)
    return mat["CSIamp"].astype(np.float32)


# ─── SentinelFi Engine ──────────────────────────────────────────────────────

class SentinelFiEngine:
    """
    Unified inference engine combining WHO + WHAT models.
    Processes raw CSI signals and returns person identity + activity.
    """

    def __init__(self, model_dir=MODEL_DIR, device=DEVICE):
        self.device = device
        print("  Loading SentinelFi models...")

        # Load WHAT model
        self.what_model = CSITransformerEncoder(num_classes=len(ACTIVITY_CLASSES), dropout=0.1).to(device)
        self.what_model.load_state_dict(torch.load(
            os.path.join(model_dir, "best_har_model.pth"), map_location=device, weights_only=True))
        self.what_model.eval()

        # Load WHO model
        self.who_model = CSIPersonTransformer(num_classes=len(PERSON_CLASSES), dropout=0.2).to(device)
        self.who_model.load_state_dict(torch.load(
            os.path.join(model_dir, "best_whofi_model.pth"), map_location=device, weights_only=True))
        self.who_model.eval()

        print(f"  Models loaded on {device}")

    @torch.no_grad()
    def predict(self, csi_raw):
        """
        Run WHO + WHAT inference on raw CSI data.
        Args: csi_raw — numpy array shape (342, 2000)
        Returns: dict with person, activity, confidences, embeddings
        """
        x = preprocess_csi(csi_raw).to(self.device)

        # WHAT prediction
        what_logits = self.what_model(x)
        what_probs = F.softmax(what_logits, dim=-1)[0].cpu().numpy()
        what_idx = what_probs.argmax()

        # WHO prediction
        who_logits = self.who_model(x)
        who_probs = F.softmax(who_logits, dim=-1)[0].cpu().numpy()
        who_idx = who_probs.argmax()

        # Embeddings
        what_emb = self.what_model.get_embedding(x)[0].cpu().numpy()
        who_emb = self.who_model.get_embedding(x)[0].cpu().numpy()

        return {
            "person_id": PERSON_CLASSES[who_idx],
            "person_confidence": float(who_probs[who_idx]),
            "person_probs": {PERSON_CLASSES[i]: float(who_probs[i]) for i in range(len(PERSON_CLASSES))},
            "activity": ACTIVITY_CLASSES[what_idx],
            "activity_confidence": float(what_probs[what_idx]),
            "activity_probs": {ACTIVITY_CLASSES[i]: float(what_probs[i]) for i in range(len(ACTIVITY_CLASSES))},
            "who_embedding": who_emb,
            "what_embedding": what_emb,
        }

    @torch.no_grad()
    def batch_predict(self, csi_list):
        """Run inference on a list of CSI arrays."""
        return [self.predict(csi) for csi in csi_list]


# ─── Visualization ───────────────────────────────────────────────────────────

def plot_prediction(csi_raw, result, save_path, title=""):
    """Create a comprehensive prediction visualization."""
    fig = plt.figure(figsize=(18, 10))
    gs = gridspec.GridSpec(2, 3, hspace=0.35, wspace=0.3)

    # 1. CSI Heatmap
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(csi_raw[:, ::10], aspect="auto", cmap="viridis", origin="lower")
    ax1.set_xlabel("Time (downsampled)")
    ax1.set_ylabel("Subcarrier")
    ax1.set_title("CSI Amplitude Heatmap")

    # 2. Activity probabilities
    ax2 = fig.add_subplot(gs[0, 1])
    acts = list(result["activity_probs"].keys())
    act_vals = list(result["activity_probs"].values())
    colors2 = ["#4361ee" if a != result["activity"] else "#f72585" for a in acts]
    bars2 = ax2.barh(acts, act_vals, color=colors2, edgecolor="white", linewidth=0.5)
    ax2.set_xlim(0, 1)
    ax2.set_xlabel("Confidence")
    ax2.set_title(f"WHAT: {result['activity']} ({result['activity_confidence']:.1%})")
    for bar, val in zip(bars2, act_vals):
        if val > 0.05:
            ax2.text(val - 0.02, bar.get_y() + bar.get_height()/2, f"{val:.1%}",
                     va="center", ha="right", color="white", fontweight="bold", fontsize=9)

    # 3. Person probabilities (top 5)
    ax3 = fig.add_subplot(gs[0, 2])
    sorted_persons = sorted(result["person_probs"].items(), key=lambda x: x[1], reverse=True)[:7]
    p_names = [p[0] for p in sorted_persons][::-1]
    p_vals = [p[1] for p in sorted_persons][::-1]
    colors3 = ["#7209b7" if n != result["person_id"] else "#f72585" for n in p_names]
    bars3 = ax3.barh(p_names, p_vals, color=colors3, edgecolor="white", linewidth=0.5)
    ax3.set_xlim(0, 1)
    ax3.set_xlabel("Confidence")
    ax3.set_title(f"WHO: Person {result['person_id']} ({result['person_confidence']:.1%})")
    for bar, val in zip(bars3, p_vals):
        if val > 0.03:
            ax3.text(val - 0.01, bar.get_y() + bar.get_height()/2, f"{val:.1%}",
                     va="center", ha="right", color="white", fontweight="bold", fontsize=9)

    # 4. Combined result banner
    ax4 = fig.add_subplot(gs[1, :])
    ax4.axis("off")

    banner = (f"SentinelFi Detection Result\n\n"
              f"Person {result['person_id']}  is  {result['activity'].upper()}\n"
              f"Identity: {result['person_confidence']:.1%} confident  |  "
              f"Activity: {result['activity_confidence']:.1%} confident")

    ax4.text(0.5, 0.6, banner, transform=ax4.transAxes,
             ha="center", va="center", fontsize=18, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.8", facecolor="#1a1a2e", edgecolor="#4361ee",
                       linewidth=2, alpha=0.9),
             color="white", family="monospace")

    # Embedding info
    who_emb_norm = np.linalg.norm(result["who_embedding"])
    what_emb_norm = np.linalg.norm(result["what_embedding"])
    ax4.text(0.5, 0.15,
             f"WHO embedding: {EMBED_DIM}D, L2={who_emb_norm:.4f}  |  "
             f"WHAT embedding: {EMBED_DIM}D, L2={what_emb_norm:.4f}",
             transform=ax4.transAxes, ha="center", va="center", fontsize=11, color="#666")

    if title:
        fig.suptitle(title, fontsize=14, fontweight="bold", y=0.98)

    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()


def plot_batch_summary(results, save_path):
    """Plot summary statistics across a batch of predictions."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Activity distribution
    act_counts = {}
    for r in results:
        act_counts[r["activity"]] = act_counts.get(r["activity"], 0) + 1
    axes[0].bar(act_counts.keys(), act_counts.values(), color="#4361ee", edgecolor="white")
    axes[0].set_title("Detected Activities")
    axes[0].set_ylabel("Count")
    plt.setp(axes[0].get_xticklabels(), rotation=45, ha="right")

    # Person distribution
    pid_counts = {}
    for r in results:
        pid_counts[r["person_id"]] = pid_counts.get(r["person_id"], 0) + 1
    axes[1].bar(pid_counts.keys(), pid_counts.values(), color="#7209b7", edgecolor="white")
    axes[1].set_title("Detected Persons")
    axes[1].set_ylabel("Count")
    plt.setp(axes[1].get_xticklabels(), rotation=45, ha="right")

    # Confidence distribution
    act_conf = [r["activity_confidence"] for r in results]
    who_conf = [r["person_confidence"] for r in results]
    axes[2].hist(act_conf, bins=20, alpha=0.7, label="Activity", color="#4361ee")
    axes[2].hist(who_conf, bins=20, alpha=0.7, label="Person ID", color="#7209b7")
    axes[2].set_title("Confidence Distribution")
    axes[2].set_xlabel("Confidence")
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Batch summary saved to {save_path}")


# ─── Demo ────────────────────────────────────────────────────────────────────

def run_demo(engine):
    """Run inference demo on random test samples from both datasets."""
    print("\n[2/3] Running inference demo...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    results = []

    # Sample from HAR test set (we know the activity ground truth)
    print("\n  --- HAR Test Samples ---")
    for cls in ACTIVITY_CLASSES:
        cls_dir = os.path.join(HAR_DATA, cls)
        if not os.path.isdir(cls_dir):
            continue
        files = sorted([f for f in os.listdir(cls_dir) if f.endswith(".mat")])[:2]
        for fname in files:
            csi = load_csi_file(os.path.join(cls_dir, fname))
            t0 = time.time()
            result = engine.predict(csi)
            latency = (time.time() - t0) * 1000

            correct = "OK" if result["activity"] == cls else "MISS"
            print(f"    {fname:>15s} | GT: {cls:>6s} | Pred: {result['activity']:>6s} "
                  f"({result['activity_confidence']:.1%}) | Person: {result['person_id']} "
                  f"({result['person_confidence']:.1%}) | {latency:.0f}ms [{correct}]")

            result["ground_truth_activity"] = cls
            result["latency_ms"] = latency
            results.append(result)

            # Save visualization for first sample of each class
            if fname == files[0]:
                plot_prediction(csi, result,
                    os.path.join(OUTPUT_DIR, f"pred_har_{cls}.png"),
                    title=f"Ground Truth Activity: {cls}")

    # Sample from HumanID test set (we know the person ground truth)
    print("\n  --- HumanID Test Samples ---")
    for pid in PERSON_CLASSES[:5]:  # first 5 persons
        pid_dir = os.path.join(HUMANID_DATA, pid)
        if not os.path.isdir(pid_dir):
            continue
        files = sorted([f for f in os.listdir(pid_dir) if f.endswith(".mat")])[:2]
        for fname in files:
            csi = load_csi_file(os.path.join(pid_dir, fname))
            t0 = time.time()
            result = engine.predict(csi)
            latency = (time.time() - t0) * 1000

            correct = "OK" if result["person_id"] == pid else "MISS"
            print(f"    {fname:>15s} | GT Person: {pid} | Pred: {result['person_id']} "
                  f"({result['person_confidence']:.1%}) | Activity: {result['activity']} "
                  f"({result['activity_confidence']:.1%}) | {latency:.0f}ms [{correct}]")

            result["ground_truth_person"] = pid
            result["latency_ms"] = latency
            results.append(result)

    return results


def run_single(engine, filepath):
    """Run inference on a single .mat file."""
    print(f"\n  Processing: {filepath}")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    csi = load_csi_file(filepath)
    t0 = time.time()
    result = engine.predict(csi)
    latency = (time.time() - t0) * 1000

    print(f"\n  ┌─────────────────────────────────────────┐")
    print(f"  │  SentinelFi Detection Result            │")
    print(f"  ├─────────────────────────────────────────┤")
    print(f"  │  WHO  : Person {result['person_id']:>3s}  ({result['person_confidence']:>6.1%})    │")
    print(f"  │  WHAT : {result['activity']:>6s}      ({result['activity_confidence']:>6.1%})    │")
    print(f"  │  Latency: {latency:.0f}ms                       │")
    print(f"  └─────────────────────────────────────────┘")

    fname = os.path.splitext(os.path.basename(filepath))[0]
    plot_prediction(csi, result, os.path.join(OUTPUT_DIR, f"pred_{fname}.png"))
    print(f"  Visualization saved to inference_output/pred_{fname}.png")
    return result


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="SentinelFi Combined Inference")
    parser.add_argument("--sample", type=str, help="Path to a single .mat file")
    args = parser.parse_args()

    print("+" + "=" * 55 + "+")
    print("|  SentinelFi — Combined WHO + WHAT Inference        |")
    print("+" + "=" * 55 + "+")

    print("\n[1/3] Initializing engine...")
    engine = SentinelFiEngine()

    if args.sample:
        run_single(engine, args.sample)
    else:
        results = run_demo(engine)

        print(f"\n[3/3] Generating summary...")
        plot_batch_summary(results, os.path.join(OUTPUT_DIR, "batch_summary.png"))

        # Compute demo accuracy
        har_results = [r for r in results if "ground_truth_activity" in r]
        pid_results = [r for r in results if "ground_truth_person" in r]

        if har_results:
            har_acc = sum(1 for r in har_results if r["activity"] == r["ground_truth_activity"]) / len(har_results) * 100
            print(f"  HAR accuracy on demo samples: {har_acc:.1f}% ({len(har_results)} samples)")
        if pid_results:
            pid_acc = sum(1 for r in pid_results if r["person_id"] == r["ground_truth_person"]) / len(pid_results) * 100
            print(f"  Person ID accuracy on demo samples: {pid_acc:.1f}% ({len(pid_results)} samples)")

        avg_latency = np.mean([r["latency_ms"] for r in results])
        print(f"  Average inference latency: {avg_latency:.0f}ms")

        # Save results JSON
        json_results = [{k: v for k, v in r.items() if not isinstance(v, np.ndarray)} for r in results]
        with open(os.path.join(OUTPUT_DIR, "inference_results.json"), "w") as f:
            json.dump(json_results, f, indent=2)

    print(f"\n  All outputs in: {OUTPUT_DIR}")
    print("=" * 57)
    print("DONE")


if __name__ == "__main__":
    main()
