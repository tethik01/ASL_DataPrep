import argparse, json, os, pathlib, sys
import numpy as np
import cv2
import pandas as pd
from tqdm import tqdm

# MediaPipe
import mediapipe as mp

def norm_landmarks(landmarks, width, height):
    # Normalize x,y by width/height, keep z as-is (approx. depth in MP coords)
    for i in range(0, len(landmarks), 3):
        landmarks[i]   = landmarks[i] / max(1.0, width)
        landmarks[i+1] = landmarks[i+1] / max(1.0, height)
    return landmarks

def extract_from_video(path, fps_target=25):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or fps_target
    stride = max(1, int(round(src_fps / fps_target)))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    mp_holistic = mp.solutions.holistic
    with mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        enable_segmentation=False,
        refine_face_landmarks=True,
    ) as holistic:
        seq = []
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok: break
            idx += 1
            if idx % stride != 0: 
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = holistic.process(rgb)

            feats = []
            def push(lms):
                if not lms: 
                    return [0.0, 0.0, 0.0]
                out = []
                for lm in lms.landmark:
                    out.extend([lm.x * W, lm.y * H, lm.z])
                return out

            # Order: pose(33), face(468), left hand(21), right hand(21)
            pose = push(res.pose_landmarks)
            face = push(res.face_landmarks)
            lh   = push(res.left_hand_landmarks)
            rh   = push(res.right_hand_landmarks)

            feats = pose + face + lh + rh
            feats = norm_landmarks(feats, W, H)
            seq.append(feats)

    cap.release()
    X = np.array(seq, dtype=np.float32)  # [T, D]
    return X

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", required=True, help="data/raw folder with class subfolders")
    ap.add_argument("--out_dir", required=True, help="output folder for .npz sequences")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--min_frames", type=int, default=8)
    args = ap.parse_args()

    in_dir = pathlib.Path(args.input_dir)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    classes = [d for d in in_dir.iterdir() if d.is_dir()]
    if not classes:
        print(f"No class folders found in {in_dir}", file=sys.stderr); sys.exit(1)

    count = 0
    for cls_dir in classes:
        label = cls_dir.name
        vids = sorted([p for p in cls_dir.glob("**/*.mp4")])
        for v in tqdm(vids, desc=f"{label}", unit="vid"):
            try:
                X = extract_from_video(v, fps_target=args.fps)
                if X.shape[0] < args.min_frames:
                    continue
                out_path = out_dir / f"{label}__{v.stem}.npz"
                np.savez_compressed(out_path, X=X, label=label)
                count += 1
            except Exception as e:
                print(f"[WARN] {v}: {e}", file=sys.stderr)
    print(f"Saved {count} sequences to {out_dir}")

if __name__ == "__main__":
    main()
