"""Compare sign detectors on the held-out ETSC test scenes (precision/recall at IoU >= 0.5).

Uses the app's own preprocessing and post-processing (signrec.SignDetector: letterbox, thresholds, NMS),
so numbers reflect what the app sees. Reports per source dataset (incl. Poland) and per sign size.

Usage (from ml/):
    .venv\\Scripts\\python training\\evaluate_detector.py models\\sign_detector.tflite path\\to\\new.tflite
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ML = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ML))
from signrec.detector import SignDetector  # noqa: E402

SIZES = ((0, 32, "small <32px"), (32, 96, "medium 32-96px"), (96, 1e9, "large >96px"))


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("models", type=Path, nargs="+")
    p.add_argument("--etsc", type=Path, default=ML / "data" / "raw" / "etsc" / "etsc_yolo")
    p.add_argument("--split", default="test")
    args = p.parse_args()

    with (ML / "training" / "class_map.csv").open(encoding="utf-8") as f:
        sign_classes = {int(r["source_class"]) for r in csv.DictReader(f)
                        if r["dataset"] == "etsc" and r["code"] != "Unknown"}
    images = args.etsc / "images" / args.split
    items = [json.loads(line) for line in (images / "metadata.jsonl").read_text(encoding="utf-8").splitlines()
             if line.strip()]
    detectors = {m: SignDetector(m) for m in args.models}
    # stats[model][group] = [true positives, ground-truth boxes, predicted boxes]
    stats = {m: defaultdict(lambda: [0, 0, 0]) for m in args.models}

    for item in items:
        img = cv2.imread(str(images / item["file_name"]))
        h, w = img.shape[:2]
        # Metadata labels are 1-based (classes.xlsx); class_map.csv uses the 0-based YOLO ids.
        truth = [b for b, label in zip(item["bboxes"], item["labels"]) if label - 1 in sign_classes]
        groups = ["all", item["dataset"]]
        for model, detector in detectors.items():
            preds = [(d.x1 * w, d.y1 * h, d.x2 * w, d.y2 * h) for d in detector.detect(img)]
            matched = set()
            for t in truth:
                side = min(t[2] - t[0], t[3] - t[1])
                size = next(name for lo, hi, name in SIZES if lo <= side < hi)
                best = max(((iou(t, pr), k) for k, pr in enumerate(preds) if k not in matched), default=(0, -1))
                hit = best[0] >= 0.5
                if hit:
                    matched.add(best[1])
                for g in (*groups, size):
                    stats[model][g][0] += hit
                    stats[model][g][1] += 1
            for g in groups:
                stats[model][g][2] += len(preds)

    names = sorted({g for s in stats.values() for g in s}, key=lambda g: (g != "all", g in [n for *_, n in SIZES], g))
    print(f"{'group':22s}" + "".join(f"{m.name[:26]:>30s}" for m in args.models))
    for g in names:
        row = f"{g:22s}"
        for m in args.models:
            tp, gt, pred = stats[m][g]
            recall = tp / gt if gt else float("nan")
            precision = f"P {tp / pred:.0%}" if pred else "      "
            row += f"{'R ' + format(recall, '.0%'):>12s} {precision:>8s} n={gt:<6d}"
        print(row)


if __name__ == "__main__":
    main()
