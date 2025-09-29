import argparse
import tensorflow as tf

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--out_path", required=True)
    ap.add_argument("--quantize", action="store_true")
    args = ap.parse_args()

    model = tf.keras.models.load_model(args.model_path)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    if args.quantize:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()
    with open(args.out_path, "wb") as f:
        f.write(tflite_model)
    print(f"Saved TFLite to {args.out_path}")

if __name__ == "__main__":
    main()
