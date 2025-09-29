import argparse, pathlib, pandas as pd, numpy as np, json, random

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--landmarks_dir", required=True)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--val_split", type=float, default=0.1)
    ap.add_argument("--test_split", type=float, default=0.1)
    args = ap.parse_args()

    lm_dir = pathlib.Path(args.landmarks_dir)
    rows = []
    for p in lm_dir.glob("*.npz"):
        name = p.stem
        if "__" in name:
            label, clip = name.split("__", 1)
        else:
            label = "UNKNOWN"
        rows.append({"path": str(p), "label": label})

    df = pd.DataFrame(rows).sample(frac=1.0, random_state=42).reset_index(drop=True)

    # Stratified split
    from sklearn.model_selection import train_test_split
    train_df, temp_df = train_test_split(df, test_size=args.val_split + args.test_split, 
                                         stratify=df["label"], random_state=42)
    rel = args.test_split / (args.val_split + args.test_split + 1e-9)
    val_df, test_df = train_test_split(temp_df, test_size=rel, stratify=temp_df["label"], random_state=42)

    out = []
    for split_name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        split_df = split_df.copy()
        split_df["split"] = split_name
        out.append(split_df)
    final = pd.concat(out, ignore_index=True)
    final.to_csv(args.out_csv, index=False)
    print(f"Saved index CSV to {args.out_csv} | counts:",
          final.groupby('split').size().to_dict())

if __name__ == "__main__":
    main()
