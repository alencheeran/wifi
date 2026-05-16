"""
NTU-Fi HumanID Dataset Loader Verification Script
====================================================
Checks:
  1. Directory structure & file counts per person ID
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

# Force UTF-8 stdout on Windows
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# ── Configuration ────────────────────────────────────────────────────────────
DATA_ROOT = os.path.join(os.path.dirname(__file__), "..", "NTU-Fi-HumanID", "NTU-Fi-HumanID")
TRAIN_DIR = os.path.join(DATA_ROOT, "train_amp")
TEST_DIR  = os.path.join(DATA_ROOT, "test_amp")


def discover_classes(split_dir):
    """Auto-discover class folders (person IDs) in a split directory."""
    if not os.path.isdir(split_dir):
        return []
    return sorted([d for d in os.listdir(split_dir)
                   if os.path.isdir(os.path.join(split_dir, d))])


# ── Helpers ──────────────────────────────────────────────────────────────────

def check_scipy():
    try:
        import scipy.io  # noqa: F401
        print("[OK]  scipy is installed.")
        return True
    except ImportError:
        print("[FAIL] scipy is NOT installed. Run: pip install scipy")
        return False


def check_directory_structure(classes_train, classes_test):
    print("\n" + "=" * 65)
    print("1. DIRECTORY STRUCTURE CHECK")
    print("=" * 65)
    all_ok = True

    for split_name, split_dir, classes in [
        ("train_amp", TRAIN_DIR, classes_train),
        ("test_amp",  TEST_DIR,  classes_test),
    ]:
        if not os.path.isdir(split_dir):
            print(f"  [FAIL] Missing split directory: {split_dir}")
            all_ok = False
            continue
        print(f"  [OK]  {split_name}/ exists  ({len(classes)} person IDs)")

        for cls in classes:
            cls_dir = os.path.join(split_dir, cls)
            n_files = len([f for f in os.listdir(cls_dir) if f.endswith(".mat")])
            print(f"    [OK]  {cls}/  ->  {n_files:>4d} .mat files")

    # Check for ID mismatches
    if set(classes_train) != set(classes_test):
        missing_in_test  = set(classes_train) - set(classes_test)
        missing_in_train = set(classes_test) - set(classes_train)
        if missing_in_test:
            print(f"  [WARN] IDs in train but not test: {sorted(missing_in_test)}")
        if missing_in_train:
            print(f"  [WARN] IDs in test but not train: {sorted(missing_in_train)}")
    else:
        print(f"  [OK]  Train and test have identical person IDs")

    # Check for gaps in numbering
    all_ids = sorted(set(classes_train) | set(classes_test))
    numeric_ids = [int(x) for x in all_ids if x.isdigit()]
    if numeric_ids:
        expected = set(range(min(numeric_ids), max(numeric_ids) + 1))
        actual   = set(numeric_ids)
        missing  = expected - actual
        if missing:
            print(f"  [INFO] Missing person IDs in sequence: {sorted(missing)}")

    return all_ok


def load_and_inspect(split_name, split_dir, classes):
    import scipy.io as sio

    print(f"\n{'=' * 65}")
    print(f"2. DATA INSPECTION  --  {split_name}")
    print("=" * 65)

    stats = {}
    errors = []

    for cls in classes:
        cls_dir = os.path.join(split_dir, cls)
        mat_files = sorted([f for f in os.listdir(cls_dir) if f.endswith(".mat")])
        shapes = []
        dtypes = set()
        data_keys_found = set()
        mins, maxs = [], []
        nan_count = 0
        inf_count = 0
        load_errors = 0

        for fname in mat_files:
            fpath = os.path.join(cls_dir, fname)
            try:
                mat = sio.loadmat(fpath)
                data_keys = [k for k in mat.keys() if not k.startswith("__")]
                if not data_keys:
                    errors.append(f"  [WARN] {fpath}: no data keys found")
                    load_errors += 1
                    continue

                for key in data_keys:
                    data_keys_found.add(key)
                    arr = mat[key]
                    if not isinstance(arr, np.ndarray):
                        continue
                    shapes.append(arr.shape)
                    dtypes.add(str(arr.dtype))
                    if np.issubdtype(arr.dtype, np.floating):
                        mins.append(float(np.nanmin(arr)))
                        maxs.append(float(np.nanmax(arr)))
                        nan_count += int(np.isnan(arr).sum())
                        inf_count += int(np.isinf(arr).sum())
                    elif np.issubdtype(arr.dtype, np.complexfloating):
                        mins.append(float(np.nanmin(np.abs(arr))))
                        maxs.append(float(np.nanmax(np.abs(arr))))
                    elif np.issubdtype(arr.dtype, np.integer):
                        mins.append(float(arr.min()))
                        maxs.append(float(arr.max()))

            except Exception as e:
                errors.append(f"  [FAIL] Cannot load {fpath}: {e}")
                load_errors += 1

        unique_shapes = list(set(shapes))
        print(f"\n  Person ID: {cls}")
        print(f"    Files loaded  : {len(mat_files) - load_errors}/{len(mat_files)}")
        print(f"    Data key(s)   : {sorted(data_keys_found)}")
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
        print(f"\n  --- Errors / Warnings ({len(errors)}) ---")
        for e in errors:
            print(e)

    return stats


def class_balance_report(classes, train_stats, test_stats):
    print(f"\n{'=' * 65}")
    print("3. CLASS BALANCE SUMMARY")
    print("=" * 65)
    print(f"  {'Person ID':>10s}  {'Train':>6s}  {'Test':>6s}  {'Total':>6s}")
    print(f"  {'----------':>10s}  {'------':>6s}  {'------':>6s}  {'------':>6s}")
    total_train = total_test = 0
    train_counts = []
    test_counts  = []

    all_classes = sorted(set(classes))
    for cls in all_classes:
        tr = train_stats.get(cls, {}).get("loaded", 0)
        te = test_stats.get(cls, {}).get("loaded", 0)
        total_train += tr
        total_test += te
        train_counts.append(tr)
        test_counts.append(te)
        print(f"  {cls:>10s}  {tr:>6d}  {te:>6d}  {tr + te:>6d}")

    print(f"  {'----------':>10s}  {'------':>6s}  {'------':>6s}  {'------':>6s}")
    print(f"  {'TOTAL':>10s}  {total_train:>6d}  {total_test:>6d}  {total_train + total_test:>6d}")

    # Balance analysis
    if train_counts:
        min_tr, max_tr = min(train_counts), max(train_counts)
        min_te, max_te = min(test_counts), max(test_counts)
        print(f"\n  Train range  : {min_tr} - {max_tr}  (ratio: {max_tr/max(min_tr,1):.2f}x)")
        print(f"  Test range   : {min_te} - {max_te}  (ratio: {max_te/max(min_te,1):.2f}x)")
        if max_tr / max(min_tr, 1) > 2.0:
            print("  [WARN] Significant class imbalance in training set!")
        else:
            print("  [OK]   Classes are reasonably balanced.")


def sample_deep_dive():
    import scipy.io as sio

    print(f"\n{'=' * 65}")
    print("4. SAMPLE FILE DEEP DIVE")
    print("=" * 65)

    # Find first available sample
    classes = discover_classes(TRAIN_DIR)
    if not classes:
        print("  [SKIP] No classes found")
        return

    cls = classes[0]
    cls_dir = os.path.join(TRAIN_DIR, cls)
    files = sorted([f for f in os.listdir(cls_dir) if f.endswith(".mat")])
    if not files:
        print(f"  [SKIP] No .mat files in {cls_dir}")
        return

    sample_path = os.path.join(cls_dir, files[0])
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
            if arr.size > 0 and np.issubdtype(arr.dtype, np.number):
                if np.issubdtype(arr.dtype, np.complexfloating):
                    print(f"    |min|  = {np.min(np.abs(arr))}")
                    print(f"    |max|  = {np.max(np.abs(arr))}")
                    print(f"    |mean| = {np.mean(np.abs(arr)):.6f}")
                    print(f"    |std|  = {np.std(np.abs(arr)):.6f}")
                else:
                    print(f"    min    = {np.min(arr)}")
                    print(f"    max    = {np.max(arr)}")
                    print(f"    mean   = {np.mean(arr):.6f}")
                    print(f"    std    = {np.std(arr):.6f}")
                print(f"    sample = {arr.flat[:5]}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("+" + "=" * 63 + "+")
    print("|    NTU-Fi HumanID  --  Dataset Loader Verification          |")
    print("+" + "=" * 63 + "+")
    print(f"  Data root : {DATA_ROOT}")

    if not check_scipy():
        sys.exit(1)

    classes_train = discover_classes(TRAIN_DIR)
    classes_test  = discover_classes(TEST_DIR)

    print(f"\n  Discovered {len(classes_train)} train classes, {len(classes_test)} test classes")

    if not check_directory_structure(classes_train, classes_test):
        print("\n[ABORT] Directory structure issues found.")
        sys.exit(1)

    train_stats = load_and_inspect("train_amp", TRAIN_DIR, classes_train)
    test_stats  = load_and_inspect("test_amp",  TEST_DIR,  classes_test)

    all_classes = sorted(set(classes_train) | set(classes_test))
    class_balance_report(all_classes, train_stats, test_stats)
    sample_deep_dive()

    print(f"\n{'=' * 65}")
    print("VERIFICATION COMPLETE")
    print("=" * 65)


if __name__ == "__main__":
    main()
