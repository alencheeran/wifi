"""
NTU-Fi HAR Dataset Loader Verification Script
================================================
Checks:
  1. Directory structure & file counts per class
  2. .mat file readability (scipy.io.loadmat)
  3. Array shape consistency within each class
  4. Data type, value range, NaN/Inf sanity
  5. Class balance overview
  6. Quick summary statistics
"""

import os
import sys
import io
import numpy as np

# Force UTF-8 stdout on Windows to avoid encoding errors
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# ── Configuration ────────────────────────────────────────────────────────────
DATA_ROOT = os.path.join(os.path.dirname(__file__), "NTU-Fi_HAR")
TRAIN_DIR = os.path.join(DATA_ROOT, "train_amp")
TEST_DIR  = os.path.join(DATA_ROOT, "test_amp")
CLASSES   = ["box", "circle", "clean", "fall", "run", "walk"]

# ── Helpers ──────────────────────────────────────────────────────────────────

def check_scipy():
    """Verify scipy is installed."""
    try:
        import scipy.io  # noqa: F401
        print("[OK]  scipy is installed.")
        return True
    except ImportError:
        print("[FAIL] scipy is NOT installed. Run: pip install scipy")
        return False


def check_directory_structure():
    """Verify expected directories exist."""
    print("\n" + "=" * 60)
    print("1. DIRECTORY STRUCTURE CHECK")
    print("=" * 60)
    all_ok = True

    for split_name, split_dir in [("train_amp", TRAIN_DIR), ("test_amp", TEST_DIR)]:
        if not os.path.isdir(split_dir):
            print(f"  [FAIL] Missing split directory: {split_dir}")
            all_ok = False
            continue
        print(f"  [OK]  {split_name}/ exists")

        for cls in CLASSES:
            cls_dir = os.path.join(split_dir, cls)
            if not os.path.isdir(cls_dir):
                print(f"    [FAIL] Missing class directory: {cls_dir}")
                all_ok = False
            else:
                n_files = len([f for f in os.listdir(cls_dir) if f.endswith(".mat")])
                print(f"    [OK]  {cls:>8s}/  →  {n_files:>4d} .mat files")

    return all_ok


def load_and_inspect(split_name, split_dir):
    """Load every .mat file in a split; report shapes, dtypes, value ranges."""
    import scipy.io as sio

    print(f"\n{'=' * 60}")
    print(f"2. DATA INSPECTION  —  {split_name}")
    print("=" * 60)

    stats = {}
    errors = []

    for cls in CLASSES:
        cls_dir = os.path.join(split_dir, cls)
        if not os.path.isdir(cls_dir):
            continue

        mat_files = sorted([f for f in os.listdir(cls_dir) if f.endswith(".mat")])
        shapes = []
        dtypes = set()
        mins, maxs = [], []
        nan_count = 0
        inf_count = 0
        load_errors = 0

        for fname in mat_files:
            fpath = os.path.join(cls_dir, fname)
            try:
                mat = sio.loadmat(fpath)
                # Find the actual data key (skip __header__, __version__, __globals__)
                data_keys = [k for k in mat.keys() if not k.startswith("__")]
                if not data_keys:
                    errors.append(f"  [WARN] {fpath}: no data keys found (only metadata)")
                    load_errors += 1
                    continue

                for key in data_keys:
                    arr = mat[key]
                    if not isinstance(arr, np.ndarray):
                        continue
                    shapes.append(arr.shape)
                    dtypes.add(str(arr.dtype))
                    if np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.complexfloating):
                        mins.append(float(np.nanmin(np.abs(arr) if np.issubdtype(arr.dtype, np.complexfloating) else arr)))
                        maxs.append(float(np.nanmax(np.abs(arr) if np.issubdtype(arr.dtype, np.complexfloating) else arr)))
                        nan_count += int(np.isnan(arr).sum()) if not np.issubdtype(arr.dtype, np.complexfloating) else 0
                        inf_count += int(np.isinf(arr).sum()) if not np.issubdtype(arr.dtype, np.complexfloating) else 0
                    elif np.issubdtype(arr.dtype, np.integer):
                        mins.append(float(arr.min()))
                        maxs.append(float(arr.max()))

            except Exception as e:
                errors.append(f"  [FAIL] Cannot load {fpath}: {e}")
                load_errors += 1

        # ── Report per class ─────────────────────────────────────────
        unique_shapes = list(set(shapes))
        print(f"\n  Class: {cls}")
        print(f"    Files loaded  : {len(mat_files) - load_errors}/{len(mat_files)}")
        print(f"    Data key(s)   : {data_keys if data_keys else 'N/A'}")
        print(f"    Unique shapes : {unique_shapes}")
        print(f"    Dtypes        : {dtypes}")
        if mins:
            print(f"    Value range   : [{min(mins):.4f}, {max(maxs):.4f}]")
        print(f"    NaN elements  : {nan_count}")
        print(f"    Inf elements  : {inf_count}")
        if load_errors:
            print(f"    Load errors   : {load_errors}")

        stats[cls] = {
            "total": len(mat_files),
            "loaded": len(mat_files) - load_errors,
            "shapes": unique_shapes,
        }

    if errors:
        print(f"\n  ─── Errors / Warnings ({len(errors)}) ───")
        for e in errors:
            print(e)

    return stats


def class_balance_report(train_stats, test_stats):
    """Print a class balance summary table."""
    print(f"\n{'=' * 60}")
    print("3. CLASS BALANCE SUMMARY")
    print("=" * 60)
    print(f"  {'Class':>8s}  {'Train':>6s}  {'Test':>6s}  {'Total':>6s}")
    print(f"  {'─' * 8}  {'─' * 6}  {'─' * 6}  {'─' * 6}")
    total_train = total_test = 0
    for cls in CLASSES:
        tr = train_stats.get(cls, {}).get("loaded", 0)
        te = test_stats.get(cls, {}).get("loaded", 0)
        total_train += tr
        total_test += te
        print(f"  {cls:>8s}  {tr:>6d}  {te:>6d}  {tr + te:>6d}")
    print(f"  {'─' * 8}  {'─' * 6}  {'─' * 6}  {'─' * 6}")
    print(f"  {'TOTAL':>8s}  {total_train:>6d}  {total_test:>6d}  {total_train + total_test:>6d}")


def sample_visualization_check():
    """Load one sample and print its details to confirm end-to-end readability."""
    import scipy.io as sio

    print(f"\n{'=' * 60}")
    print("4. SAMPLE FILE DEEP DIVE")
    print("=" * 60)

    sample_path = os.path.join(TRAIN_DIR, "box", "box0.mat")
    if not os.path.isfile(sample_path):
        print(f"  [SKIP] Sample file not found: {sample_path}")
        return

    mat = sio.loadmat(sample_path)
    print(f"  File : {sample_path}")
    print(f"  Keys : {list(mat.keys())}")

    for key in mat:
        if key.startswith("__"):
            continue
        arr = mat[key]
        if isinstance(arr, np.ndarray):
            print(f"\n  Key '{key}':")
            print(f"    shape  = {arr.shape}")
            print(f"    dtype  = {arr.dtype}")
            print(f"    nbytes = {arr.nbytes / 1024:.1f} KB")
            if arr.size > 0:
                if np.issubdtype(arr.dtype, np.number):
                    print(f"    min    = {np.min(np.abs(arr)) if np.issubdtype(arr.dtype, np.complexfloating) else np.min(arr)}")
                    print(f"    max    = {np.max(np.abs(arr)) if np.issubdtype(arr.dtype, np.complexfloating) else np.max(arr)}")
                    print(f"    mean   = {np.mean(np.abs(arr)) if np.issubdtype(arr.dtype, np.complexfloating) else np.mean(arr):.6f}")
                    print(f"    std    = {np.std(np.abs(arr)) if np.issubdtype(arr.dtype, np.complexfloating) else np.std(arr):.6f}")
                print(f"    sample = {arr.flat[:5]}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("╔══════════════════════════════════════════════════════════╗")
    print("║       NTU-Fi HAR  —  Dataset Loader Verification        ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print(f"  Data root : {DATA_ROOT}")

    if not check_scipy():
        sys.exit(1)

    if not check_directory_structure():
        print("\n[ABORT] Directory structure issues found. Fix them first.")
        sys.exit(1)

    train_stats = load_and_inspect("train_amp", TRAIN_DIR)
    test_stats  = load_and_inspect("test_amp",  TEST_DIR)

    class_balance_report(train_stats, test_stats)
    sample_visualization_check()

    print(f"\n{'=' * 60}")
    print("VERIFICATION COMPLETE ✓")
    print("=" * 60)


if __name__ == "__main__":
    main()
