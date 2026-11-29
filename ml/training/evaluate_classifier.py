"""Evaluate a trained classifier run on the held-out test set (float and INT8 TFLite).

Uses the same preprocessing as the app (stretch to model size, RGB, pixel / 255).
Writes report.json (overall + per-source + per-class metrics, top confusions) into the run folder.

Usage (from ml/):
    .venv-train\\Scripts\\python training\\evaluate_classifier.py training\\runs\\classifier-YYYYMMDD-HHMMSS
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter
from sklearn.metrics import classification_report

ML = Path(__file__).resolve().parent.parent


def predict(model_path: Path, images: np.ndarray) -> np.ndarray:
    interpreter = Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    inp, out = interpreter.get_input_details()[0], interpreter.get_output_details()[0]
    _, h, w, _ = inp["shape"]
    preds = np.empty(len(images), np.int32)
    for i, img in enumerate(images):
        x = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)[None].astype(np.float32) / 255.0
        if inp["dtype"] == np.int8:
            scale, zero = inp["quantization"]
            x = np.clip(np.round(x / scale + zero), -128, 127).astype(np.int8)
        interpreter.set_tensor(inp["index"], x)
        interpreter.invoke()
        preds[i] = interpreter.get_tensor(out["index"])[0].argmax()
    return preds


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--data", type=Path, default=ML / "data" / "classification")
    args = p.parse_args()

    test = np.load(args.data / "test.npz")
    images, labels, sources = test["images"], test["labels"], test["sources"]
    names = (args.run / "labels.txt").read_text(encoding="utf-8").splitlines()

    report = {}
    for variant in ("sign_classifier.tflite", "sign_classifier_int8.tflite"):
        preds = predict(args.run / variant, images)
        per_class = classification_report(labels, preds, labels=range(len(names)), target_names=names,
                                          output_dict=True, zero_division=0)
        confusions = Counter((names[t], names[p]) for t, p in zip(labels, preds) if t != p)
        report[variant] = {
            "accuracy": float((preds == labels).mean()),
            "by_source": {s: float((preds[sources == s] == labels[sources == s]).mean()) for s in np.unique(sources)},
            "per_class": {n: {k: round(v, 4) for k, v in per_class[n].items()} for n in names},
            "top_confusions": [{"true": t, "pred": p, "count": c} for (t, p), c in confusions.most_common(15)],
        }
        print(f"{variant}: accuracy {report[variant]['accuracy']:.4f} {report[variant]['by_source']}")

    worst = sorted(report["sign_classifier.tflite"]["per_class"].items(), key=lambda kv: kv[1]["f1-score"])[:8]
    print("Weakest classes (float):", ", ".join(f"{n} f1={m['f1-score']:.2f} n={int(m['support'])}" for n, m in worst))
    (args.run / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
