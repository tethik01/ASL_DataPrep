import argparse, json, os, pathlib
import numpy as np
import pandas as pd
from tqdm import tqdm

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ---- Model: Temporal ConvNet (TCN) ----
def make_tcn(input_dim, num_classes, d_model=256, n_blocks=3, dropout=0.1):
    inp = keras.Input(shape=(None, input_dim), name="seq")
    x = layers.LayerNormalization()(inp)
    x = layers.Dense(d_model, activation="gelu")(x)
    for i in range(n_blocks):
        # Dilated depthwise separable conv block
        x_res = x
        x = layers.SeparableConv1D(d_model, kernel_size=5, padding="same", dilation_rate=2**i)(x)
        x = layers.BatchNormalization()(x); x = layers.Activation("gelu")(x)
        x = layers.Dropout(dropout)(x)
        x = layers.SeparableConv1D(d_model, kernel_size=3, padding="same", dilation_rate=2**i)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Add()([x, x_res])
        x = layers.Activation("gelu")(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inp, out)

def load_npz(path):
    d = np.load(path, allow_pickle=True)
    X = d["X"].astype(np.float32)      # [T, D]
    label = str(d["label"])
    return X, label

def pad_or_trim(X, max_len=128):
    T, D = X.shape
    if T >= max_len:
        return X[:max_len]
    pad = np.zeros((max_len - T, D), dtype=np.float32)
    return np.concatenate([X, pad], axis=0)

def gen_batches(index_df, label2id, batch_size=32, max_len=128, shuffle=True):
    paths = index_df["path"].tolist()
    labels = index_df["label"].tolist()
    idxs = np.arange(len(paths))
    while True:
        if shuffle:
            np.random.shuffle(idxs)
        batch_X, batch_y = [], []
        for i in idxs:
            X, lab = load_npz(paths[i])
            X = pad_or_trim(X, max_len=max_len)
            y = label2id[lab]
            batch_X.append(X)
            batch_y.append(y)
            if len(batch_X) == batch_size:
                yield np.stack(batch_X), keras.utils.to_categorical(batch_y, num_classes=len(label2id))
                batch_X, batch_y = [], []
        if batch_X:
            yield np.stack(batch_X), keras.utils.to_categorical(batch_y, num_classes=len(label2id))
            batch_X, batch_y = [], []

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index_csv", required=True)
    ap.add_argument("--labels_out", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--out_dir", default="outputs")
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.index_csv)
    train_df = df[df["split"]=="train"].reset_index(drop=True)
    val_df   = df[df["split"]=="val"].reset_index(drop=True)

    labels = sorted(df["label"].unique().tolist())
    label2id = {l:i for i,l in enumerate(labels)}
    json.dump({"labels": labels}, open(args.labels_out, "w"), indent=2)
    print(f"Classes: {len(labels)} saved to {args.labels_out}")

    # Infer input dim
    sample_X, _ = load_npz(train_df.iloc[0]["path"])
    D = sample_X.shape[1]

    model = make_tcn(D, len(labels), d_model=args.d_model, n_blocks=args.blocks, dropout=args.dropout)
    model.compile(optimizer=keras.optimizers.Adam(3e-4), loss="categorical_crossentropy", metrics=["accuracy"])
    model.summary()

    train_gen = gen_batches(train_df, label2id, batch_size=args.batch_size, max_len=args.max_len, shuffle=True)
    val_gen   = gen_batches(val_df,   label2id, batch_size=args.batch_size, max_len=args.max_len, shuffle=False)

    steps_tr = int(np.ceil(len(train_df) / args.batch_size))
    steps_va = int(np.ceil(len(val_df)   / args.batch_size))

    ckpt = keras.callbacks.ModelCheckpoint(filepath=str(out_dir / "best_model.keras"),
                                           save_best_only=True, monitor="val_accuracy", mode="max")
    es = keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True, monitor="val_accuracy", mode="max")

    history = model.fit(train_gen, validation_data=val_gen, epochs=args.epochs, steps_per_epoch=steps_tr,
                        validation_steps=steps_va, callbacks=[ckpt, es])

    model.save(str(out_dir / "final_model.keras"))
    print(f"Saved best to {out_dir / 'best_model.keras'} and final to {out_dir / 'final_model.keras'}")

if __name__ == "__main__":
    main()
