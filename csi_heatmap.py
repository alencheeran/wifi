"""
NTU-Fi HAR — CSI Amplitude Heatmap Visualization
==================================================
Generates a 2×3 grid of heatmaps (one per activity class)
plus a difference heatmap and per-subcarrier variance plot.

Output: csi_heatmaps.png  (saved in project root)
"""

import os
import sys
import io
import numpy as np
import scipy.io as sio
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.gridspec as gridspec

# Force UTF-8 stdout on Windows
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# ── Configuration ────────────────────────────────────────────────────────────
DATA_ROOT = os.path.join(os.path.dirname(__file__), "NTU-Fi_HAR")
TRAIN_DIR = os.path.join(DATA_ROOT, "train_amp")
CLASSES   = ["box", "circle", "clean", "fall", "run", "walk"]
SAVE_DIR  = os.path.dirname(__file__)

# Custom colormaps
CMAP_VIRIDIS = "viridis"
CMAP_THERMAL = LinearSegmentedColormap.from_list(
    "thermal", ["#0d0221", "#261447", "#6b1d5e", "#b93961",
                "#e8665d", "#f4a261", "#f7dc6f", "#ffffff"]
)


def load_sample(cls_name, index=0):
    """Load a single .mat sample by class name and index."""
    cls_dir = os.path.join(TRAIN_DIR, cls_name)
    files = sorted([f for f in os.listdir(cls_dir) if f.endswith(".mat")])
    path = os.path.join(cls_dir, files[index])
    mat = sio.loadmat(path)
    return mat["CSIamp"]


def load_class_mean(cls_name, max_samples=50):
    """Compute the mean CSI amplitude across multiple samples for a class."""
    cls_dir = os.path.join(TRAIN_DIR, cls_name)
    files = sorted([f for f in os.listdir(cls_dir) if f.endswith(".mat")])[:max_samples]
    arrays = []
    for f in files:
        mat = sio.loadmat(os.path.join(cls_dir, f))
        arrays.append(mat["CSIamp"])
    return np.mean(arrays, axis=0)


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 1: Single-sample heatmaps for all 6 classes
# ═══════════════════════════════════════════════════════════════════════════════

def plot_single_sample_heatmaps():
    """6-panel heatmap grid showing one sample per activity class."""
    fig, axes = plt.subplots(2, 3, figsize=(20, 10))
    fig.suptitle("CSI Amplitude Heatmaps — Single Sample per Activity",
                 fontsize=18, fontweight="bold", y=0.98, color="#1a1a2e")

    vmin, vmax = 0, 57  # global scale from verification

    for idx, cls in enumerate(CLASSES):
        ax = axes[idx // 3, idx % 3]
        data = load_sample(cls, index=0)

        im = ax.imshow(data, aspect="auto", cmap=CMAP_THERMAL,
                       vmin=vmin, vmax=vmax, interpolation="bilinear",
                       extent=[0, data.shape[1], data.shape[0], 0])

        ax.set_title(cls.upper(), fontsize=14, fontweight="bold",
                     pad=8, color="#1a1a2e")
        ax.set_xlabel("Time Step", fontsize=10)
        ax.set_ylabel("Subcarrier Index", fontsize=10)
        ax.tick_params(labelsize=8)

    # Shared colorbar
    cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Amplitude (dB)", fontsize=11, labelpad=10)
    cbar.ax.tick_params(labelsize=9)

    fig.subplots_adjust(left=0.05, right=0.90, top=0.92, bottom=0.08,
                        wspace=0.25, hspace=0.30)

    out_path = os.path.join(SAVE_DIR, "csi_heatmaps_single.png")
    fig.savefig(out_path, dpi=180, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"[SAVED] {out_path}")
    return out_path


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 2: Class-mean heatmaps (averaged over 50 samples)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_mean_heatmaps():
    """6-panel heatmap grid showing the mean CSI pattern per activity."""
    fig, axes = plt.subplots(2, 3, figsize=(20, 10))
    fig.suptitle("CSI Amplitude Heatmaps — Class Mean (avg. 50 samples)",
                 fontsize=18, fontweight="bold", y=0.98, color="#1a1a2e")

    means = {}
    vmin, vmax = 0, 57

    for idx, cls in enumerate(CLASSES):
        ax = axes[idx // 3, idx % 3]
        data = load_class_mean(cls)
        means[cls] = data

        im = ax.imshow(data, aspect="auto", cmap=CMAP_VIRIDIS,
                       vmin=vmin, vmax=vmax, interpolation="bilinear",
                       extent=[0, data.shape[1], data.shape[0], 0])

        ax.set_title(cls.upper(), fontsize=14, fontweight="bold",
                     pad=8, color="#1a1a2e")
        ax.set_xlabel("Time Step", fontsize=10)
        ax.set_ylabel("Subcarrier Index", fontsize=10)
        ax.tick_params(labelsize=8)

    cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Mean Amplitude (dB)", fontsize=11, labelpad=10)
    cbar.ax.tick_params(labelsize=9)

    fig.subplots_adjust(left=0.05, right=0.90, top=0.92, bottom=0.08,
                        wspace=0.25, hspace=0.30)

    out_path = os.path.join(SAVE_DIR, "csi_heatmaps_mean.png")
    fig.savefig(out_path, dpi=180, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"[SAVED] {out_path}")
    return out_path, means


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 3: Inter-class variance & difference analysis
# ═══════════════════════════════════════════════════════════════════════════════

def plot_variance_analysis(means):
    """
    Top:    Variance across class-means (highlights discriminative subcarrier-time regions)
    Bottom: Per-subcarrier temporal standard deviation for each class
    """
    fig = plt.figure(figsize=(20, 12))
    gs = gridspec.GridSpec(2, 1, height_ratios=[1.2, 1], hspace=0.35)

    # ── Top panel: pixel-wise variance across the 6 class-mean heatmaps ──────
    stack = np.stack([means[c] for c in CLASSES], axis=0)  # (6, 342, 2000)
    variance_map = np.var(stack, axis=0)  # (342, 2000)

    ax1 = fig.add_subplot(gs[0])
    im = ax1.imshow(variance_map, aspect="auto", cmap="inferno",
                    interpolation="bilinear",
                    extent=[0, variance_map.shape[1], variance_map.shape[0], 0])
    ax1.set_title("Inter-Class Variance Map (across 6 activity means)",
                  fontsize=15, fontweight="bold", pad=12, color="#1a1a2e")
    ax1.set_xlabel("Time Step", fontsize=11)
    ax1.set_ylabel("Subcarrier Index", fontsize=11)
    cbar1 = fig.colorbar(im, ax=ax1, fraction=0.02, pad=0.02)
    cbar1.set_label("Variance (dB²)", fontsize=10)

    # ── Bottom panel: per-subcarrier std over time for each class ────────────
    ax2 = fig.add_subplot(gs[1])
    colors = ["#e63946", "#457b9d", "#2a9d8f", "#e9c46a", "#f4a261", "#264653"]

    for idx, cls in enumerate(CLASSES):
        temporal_std = np.std(means[cls], axis=1)  # std across time per subcarrier
        ax2.plot(temporal_std, label=cls.upper(), color=colors[idx],
                 linewidth=1.4, alpha=0.85)

    ax2.set_title("Per-Subcarrier Temporal Std Dev (by class)",
                  fontsize=15, fontweight="bold", pad=12, color="#1a1a2e")
    ax2.set_xlabel("Subcarrier Index", fontsize=11)
    ax2.set_ylabel("Std Dev (dB)", fontsize=11)
    ax2.legend(loc="upper right", fontsize=10, ncol=3, framealpha=0.9)
    ax2.grid(True, alpha=0.3, linestyle="--")
    ax2.set_xlim(0, 342)

    out_path = os.path.join(SAVE_DIR, "csi_variance_analysis.png")
    fig.savefig(out_path, dpi=180, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"[SAVED] {out_path}")
    return out_path


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 4: Zoomed temporal slices (first 200 time steps, 3 subcarrier bands)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_temporal_slices():
    """Line plots of CSI amplitude over time at low/mid/high subcarrier bands."""
    bands = {"Low (SC 30)": 30, "Mid (SC 170)": 170, "High (SC 310)": 310}
    colors = ["#e63946", "#457b9d", "#2a9d8f", "#e9c46a", "#f4a261", "#264653"]
    t_end = 400  # first 400 time steps for clarity

    fig, axes = plt.subplots(1, 3, figsize=(22, 5.5), sharey=True)
    fig.suptitle("CSI Amplitude Time Series at Selected Subcarrier Bands",
                 fontsize=16, fontweight="bold", y=1.02, color="#1a1a2e")

    for ax, (band_name, sc_idx) in zip(axes, bands.items()):
        for c_idx, cls in enumerate(CLASSES):
            data = load_sample(cls, index=0)
            ax.plot(data[sc_idx, :t_end], label=cls.upper(),
                    color=colors[c_idx], linewidth=1.1, alpha=0.8)

        ax.set_title(band_name, fontsize=13, fontweight="bold", color="#1a1a2e")
        ax.set_xlabel("Time Step", fontsize=10)
        ax.grid(True, alpha=0.25, linestyle="--")
        ax.set_xlim(0, t_end)

    axes[0].set_ylabel("Amplitude (dB)", fontsize=10)
    axes[2].legend(loc="upper right", fontsize=9, ncol=2, framealpha=0.9)

    out_path = os.path.join(SAVE_DIR, "csi_temporal_slices.png")
    fig.savefig(out_path, dpi=180, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"[SAVED] {out_path}")
    return out_path


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  NTU-Fi HAR — CSI Heatmap Visualization")
    print("=" * 60)

    print("\n[1/4] Generating single-sample heatmaps...")
    p1 = plot_single_sample_heatmaps()

    print("[2/4] Computing class means & generating mean heatmaps...")
    p2, means = plot_mean_heatmaps()

    print("[3/4] Generating inter-class variance analysis...")
    p3 = plot_variance_analysis(means)

    print("[4/4] Generating temporal slice plots...")
    p4 = plot_temporal_slices()

    print(f"\n{'=' * 60}")
    print("  All figures saved:")
    print(f"    1. {p1}")
    print(f"    2. {p2}")
    print(f"    3. {p3}")
    print(f"    4. {p4}")
    print("=" * 60)


if __name__ == "__main__":
    main()
