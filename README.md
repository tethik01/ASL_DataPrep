# ASL Landmarks Starter (Real‑time, On‑device Friendly)

This repo bootstraps a **landmark‑based** American Sign Language recognizer optimized for **live** use (camera → text).  
It uses **MediaPipe Holistic** to extract hands/face/pose landmarks and a **Temporal ConvNet (TCN)** in **Keras** to classify **isolated signs** (words).

> You can train with your **3,000+ word** dataset, or start small with 10–20 words for validation.

## Quick Start

### 1) Environment
```bash
python -m venv .venv && source .venv/bin/activate  # (Windows: .venv\Scripts\activate)
pip install -r requirements.txt
```

### 2) Prepare data
Organize videos like:
```
data/raw/
  HELLO/hello_001.mp4
  HELLO/hello_002.mp4
  THANK_YOU/ty_001.mp4
  ...
```
Then extract landmarks:
```bash
python scripts/extract_landmarks.py --input_dir data/raw --out_dir data/landmarks --fps 25
```
This produces one **.npz** per clip containing:
- `X`: [T, D] float32 landmark array (hands+face+pose)
- `label`: string class label (folder name)

Build an index CSV:
```bash
python scripts/build_index.py --landmarks_dir data/landmarks --out_csv data/index.csv --val_split 0.1 --test_split 0.1
```

### 3) Train
```bash
python training/train_recognizer.py --index_csv data/index.csv --labels_out data/labels.json --epochs 40
```

### 4) Live inference (webcam)
```bash
python realtime/infer_live.py --model_path outputs/best_model.keras --labels data/labels.json
```
Press `q` to quit.

### 5) (Optional) Export TFLite
```bash
python tools/export_tflite.py --model_path outputs/best_model.keras --out_path outputs/recognizer.tflite
```

## Notes
- This starter focuses on **isolated signs**. For phrases, switch the head to **CTC** and use sliding windows.
- You can swap the TCN with a **tiny Transformer** if you prefer (hook provided).
- Keep a **camera/lighting‑shifted** validation split to estimate real‑world generalization.
