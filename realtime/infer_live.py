import argparse, json, time, numpy as np, cv2
import tensorflow as tf
from tensorflow import keras
import mediapipe as mp

def norm_landmarks(landmarks, width, height):
    for i in range(0, len(landmarks), 3):
        landmarks[i]   = landmarks[i] / max(1.0, width)
        landmarks[i+1] = landmarks[i+1] / max(1.0, height)
    return landmarks

def holistic_step(holistic, frame):
    H, W = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = holistic.process(rgb)
    def push(lms):
        if not lms: return [0.0,0.0,0.0]
        out = []
        for lm in lms.landmark:
            out.extend([lm.x*W, lm.y*H, lm.z])
        return out
    feats = push(res.pose_landmarks) + push(res.face_landmarks) + push(res.left_hand_landmarks) + push(res.right_hand_landmarks)
    return np.array(norm_landmarks(feats, W, H), dtype=np.float32)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--window", type=int, default=128, help="frames kept in the ring buffer")
    ap.add_argument("--threshold", type=float, default=0.5, help="min softmax prob to display")
    args = ap.parse_args()

    labels = json.load(open(args.labels))["labels"]
    model = keras.models.load_model(args.model_path)

    mp_holistic = mp.solutions.holistic
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam")

    with mp_holistic.Holistic(static_image_mode=False, model_complexity=1, smooth_landmarks=True, refine_face_landmarks=True) as holistic:
        ring = []
        fps_time = time.time()
        while True:
            ok, frame = cap.read()
            if not ok: break
            feats = holistic_step(holistic, frame)  # [D]
            ring.append(feats)
            if len(ring) > args.window:
                ring = ring[-args.window:]

            X = np.stack(ring, axis=0)  # [T, D]
            # Pad to window size
            if X.shape[0] < args.window:
                pad = np.zeros((args.window - X.shape[0], X.shape[1]), dtype=np.float32)
                X = np.concatenate([X, pad], axis=0)
            X = X[None, ...]  # [1, T, D]

            probs = model.predict(X, verbose=0)[0]
            top_idx = int(probs.argmax())
            top_p   = float(probs[top_idx])
            text = f"{labels[top_idx]} ({top_p:.2f})" if top_p >= args.threshold else "…"

            # draw
            fps_now = time.time()
            fps = 1.0 / max(1e-3, (fps_now - fps_time)); fps_time = fps_now
            cv2.putText(frame, f"Pred: {text}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,0), 2)
            cv2.putText(frame, f"FPS~{fps:.1f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            cv2.imshow("ASL Live", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
