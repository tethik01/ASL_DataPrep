# scripts/build_index_stratified.py
import argparse, pathlib, random, csv, math
from collections import defaultdict
from typing import List, Tuple
from sklearn.model_selection import train_test_split

def list_npz(landmarks_dir: pathlib.Path) -> List[Tuple[str, str]]:
    """Return [(path, label)] for all .npz files. Label = prefix before '__'."""
    rows = []
    for p in landmarks_dir.glob("*.npz"):
        stem = p.stem
        label = stem.split("__")[0]
        rows.append((str(p).replace("\\","/"), label))
    return rows

def stratified_split(rows, val_split, test_split, min_per_class=1, seed=1337):
    # group by label
    by_label = defaultdict(list)
    for path, label in rows:
        by_label[label].append(path)

    train, val, test = [], [], []
    rng = random.Random(seed)

    for label, paths in by_label.items():
        paths = list(paths)
        rng.shuffle(paths)
        n = len(paths)
        # sizes
        n_test = max(0, round(n * test_split))
        n_val  = max(0, round(n * val_split))
        # ensure we don't exceed
        n_test = min(n_test, n - min_per_class)
        n_val  = min(n_val,  n - n_test - min_per_class)
        # if class is tiny, force at least 1 in train, rest go to val/test greedily
        if n - (n_val + n_test) < min_per_class:
            n_val  = max(0, n_val - 1)
        # final slices
        test_paths = paths[:n_test]
        val_paths  = paths[n_test:n_test+n_val]
        train_paths = paths[n_test+n_val:]

        # fallback with sklearn if class is big enough and requested ratios are feasible
        # (keeps exact stratification proportions on larger classes)
        try:
            if n >= 5 and (n_test > 0 or n_val > 0):
                # first split test
                remain, test_paths = train_test_split(paths, test_size=n_test, random_state=seed, stratify=[label]*n) if n_test>0 else (paths, [])
                # then split val from remain
                n_remain = len(remain)
                if n_val > 0 and n_remain > n_val:
                    train_paths, val_paths = train_test_split(remain, test_size=n_val, random_state=seed, stratify=[label]*n_remain)
                else:
                    train_paths, val_paths = remain, val_paths
        except Exception:
            pass  # fall back to the simple slicing above

        train.extend([(p, label, "train") for p in train_paths])
        val.extend([(p, label, "val") for p in val_paths])
        test.extend([(p, label, "test") for p in test_paths])

    return train, val, test

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--landmarks_dir", required=True)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--val_split", type=float, default=0.2)
    ap.add_argument("--test_split", type=float, default=0.2)
    ap.add_argument("--min_per_class", type=int, default=1, help="minimum items per class kept for train")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    root = pathlib.Path(args.landmarks_dir)
    rows = list_npz(root)
    if not rows:
        raise SystemExit(f"No .npz files found under {root}")

    train, val, test = stratified_split(rows, args.val_split, args.test_split, args.min_per_class, args.seed)

    out = pathlib.Path(args.out_csv); out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path","label","split"])
        for r in train + val + test:
            w.writerow(r)

    # small summary
    from collections import Counter
    def cnt(split_rows): 
        c = Counter([lbl for _,lbl,_ in split_rows]); 
        return sum(c.values()), dict(sorted(c.items()))
    ntr, ctr = cnt(train); nva, cva = cnt(val); nts, cts = cnt(test)
    print(f"Wrote {out}")
    print(f"train: {ntr} items, classes: {len(ctr)}")
    print(f"val:   {nva} items, classes: {len(cva)}")
    print(f"test:  {nts} items, classes: {len(cts)}")

if __name__ == "__main__":
    main()
