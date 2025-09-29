# robust_extract.py
# MP4 -> landmarks .npz (pose+face+hands), tolerant thresholds, skips bad files, logs results.
# Usage:
#   python scripts/robust_extract.py --input_dir data/Words --out_dir data/landmarks --fps 25

import os, sys, argparse, pathlib, time, json
import numpy as np
import cv2
import mediapipe as mp

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", required=True, help="Folder with {label}/*.mp4 (or other extensions)")
    ap.add_argument("--out_dir",   required=True, help="Where to write .npz files")
    ap.add_argument("--fps", type=int, default=25, help="Frame sampling rate")
    ap.add_argument("--model_complexity", type=int, default=2, help="MediaPipe model_complexity (0/1/2)")
    ap.add_argument("--min_det", type=float, default=0.30, help="min_detection_confidence")
    ap.add_argument("--min_track", type=float, default=0.30, help="min_tracking_confidence")
    ap.add_argument("--refine_face", action="store_true", help="Use refine_face_landmarks=True")
    ap.add_argument("--exts", nargs="*", default=[".mp4", ".mov", ".mkv", ".avi"], help="Video extensions")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing .npz")
    ap.add_argument("--log", default=None, help="Optional log file path")
    return ap.parse_args()

def log_print(msg, logf=None):
    print(msg, flush=True)
    if logf:
        with open(logf, "a", encoding="utf-8") as f:
            f.write(str(msg) + "\n")

def xyzs(landmarks, n, w, h):
    out = np.zeros((n, 3), np.float32)
    if landmarks and getattr(landmarks, "landmark", None):
        pts = landmarks.landmark
        m = min(n, len(pts))
        for i in range(m):
            out[i, 0] = pts[i].x * w
            out[i, 1] = pts[i].y * h
            out[i, 2] = pts[i].z
    return out

def process_one(mp4_path, out_path, fps_sample, mp_params, logf=None):
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        log_print(f"[SKIP] cannot open: {mp4_path}", logf)
        return False

    real_fps = cap.get(cv2.CAP_PROP_FPS) or fps_sample
    step = max(1, int(round(real_fps / fps_sample)))

    seq = []
    Holistic = mp.solutions.holistic.Holistic
    with Holistic(**mp_params) as hol:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % step != 0:
                i += 1
                continue
            h, w = frame.shape[:2]
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = hol.process(img)

            pose  = xyzs(res.pose_landmarks, 33,  w, h)
            face  = xyzs(res.face_landmarks, 468, w, h)
            lhand = xyzs(res.left_hand_landmarks, 21, w, h)
            rhand = xyzs(res.right_hand_landmarks, 21, w, h)

            # Normalize x,y to 0..1
            for arr in (pose, face, lhand, rhand):
                if arr.size:
                    arr[:, 0] /= max(1, w)
                    arr[:, 1] /= max(1, h)

            feat = np.concatenate([pose, face, lhand, rhand], axis=0).reshape(-1)
            seq.append(feat)
            i += 1

    X = np.asarray(seq, dtype=np.float32)
    if X.size == 0:
        log_print(f"[SKIP] no frames/landmarks: {mp4_path}", logf)
        return False

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, X=X)
    log_print(f"[OK]  {out_path}  {tuple(X.shape)}", logf)
    return True

def main():
    args = parse_args()
    in_dir = pathlib.Path(args.input_dir)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.log:
        pathlib.Path(args.log).parent.mkdir(parents=True, exist_ok=True)
        open(args.log, "w").close()  # truncate

    # MediaPipe Holistic params
    mp_params = dict(
        static_image_mode=False,
        model_complexity=args.model_complexity,
        min_detection_confidence=args.min_det,
        min_tracking_confidence=args.min_track,
        refine_face_landmarks=args.refine_face,
    )

    # Collect videos
    vids = []
    for root, _, files in os.walk(in_dir):
        label = pathlib.Path(root).name  # subfolder name is label
        for f in files:
            if pathlib.Path(f).suffix.lower() in [e.lower() for e in args.exts]:
                src = pathlib.Path(root) / f
                stem = pathlib.Path(f).stem
                dst = out_dir / f"{label.upper()}__{stem}.npz"
                vids.append((src, dst, label))

    if not vids:
        log_print(f"No videos found under {in_dir}", args.log)
        sys.exit(1)

    log_print(f"Found {len(vids)} videos. Writing to {out_dir}", args.log)

    ok = 0
    start = time.time()
    for i, (src, dst, label) in enumerate(vids, 1):
        if dst.exists() and not args.overwrite:
            log_print(f"[SKIP] exists: {dst}", args.log)
            ok += 1
            continue
        try:
            if process_one(src, dst, args.fps, mp_params, args.log):
                ok += 1
        except Exception as e:
            log_print(f"[ERR]  {src} -> {e}", args.log)
        if i % 10 == 0:
            log_print(f"... {i}/{len(vids)} processed", args.log)

    dt = time.time() - start
    log_print(f"Done. {ok}/{len(vids)} files written in {dt/60:.1f} min", args.log)

if __name__ == "__main__":
    main()
