"""Compare sign detectors on the held-out ETSC test scenes (precision/recall at IoU >= 0.5).

Uses the app's own preprocessing and post-processing (signrec.SignDetector: letterbox, thresholds, NMS),
so numbers reflect what the app sees. Reports per source dataset (incl. Poland) and per sign size.
With --corrupt, every image is also degraded (blur, fog, rain, snow, dusk, JPEG; see corruptions.py) and
recall/precision are reported per condition.

Usage (from ml/):
    .venv\\Scripts\\python training\\evaluate_detector.py models\\sign_detector.tflite path\\to\\new.tflite
    .venv\\Scripts\\python training\\evaluate_detector.py models\\sign_detector.tflite --corrupt --limit 600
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
sys.path.insert(0, str(ML / "training"))
from signrec.detector import SignDetector  # noqa: E402
from signrec.config import CONTRACT  # noqa: E402

SIZES = ((0, 32, "small <32px"), (32, 96, "medium 32-96px"), (96, 1e9, "large >96px"))
# Warp bends whole scenes, not individual signs; it is evaluated on classifier crops instead.
SCENE_CORRUPTIONS = ("motion_blur", "defocus", "fog", "rain", "snow", "dark", "jpeg")


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def score(detectors: dict, items: list, images: Path, sign_classes: set, corrupt: str | None) -> dict:
    """stats[model][group] = [true positives, ground-truth boxes, predicted boxes]."""
    if corrupt:
        from corruptions import apply
    stats = {m: defaultdict(lambda: [0, 0, 0]) for m in detectors}
    for index, item in enumerate(items):
        img = cv2.imread(str(images / item["file_name"]))
        if corrupt:
            img = apply(img, corrupt, seed=index, pixels=max(3, img.shape[1] // 160))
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
    return stats


def cell(stat: list) -> str:
    tp, gt, pred = stat
    recall = f"R {tp / gt:.0%}" if gt else ""
    precision = f"P {tp / pred:.0%}" if pred else ""
    return f"{recall:>6s} {precision:>6s}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("models", type=Path, nargs="+")
    p.add_argument("--etsc", type=Path, default=ML / "data" / "raw" / "etsc" / "etsc_yolo")
    p.add_argument("--split", default="test")
    p.add_argument("--corrupt", action="store_true", help="Also evaluate under blur/weather/low light/JPEG")
    p.add_argument("--limit", type=int, help="Evaluate ~N images spread evenly over all datasets (faster)")
    p.add_argument("--threshold", type=float, help="Detector score threshold (default: the contract's)")
    args = p.parse_args()

    with (ML / "training" / "class_map.csv").open(encoding="utf-8") as f:
        sign_classes = {int(r["source_class"]) for r in csv.DictReader(f)
                        if r["dataset"] == "etsc" and r["code"] != "Unknown"}
    images = args.etsc / "images" / args.split
    items = [json.loads(line) for line in (images / "metadata.jsonl").read_text(encoding="utf-8").splitlines()
             if line.strip()]
    if args.limit and args.limit < len(items):  # metadata is grouped by dataset, so take every k-th scene
        items = items[::-(-len(items) // args.limit)]
    config = {**CONTRACT["detector"], **({"score_threshold": args.threshold} if args.threshold else {})}
    detectors = {m: SignDetector(m, config) for m in args.models}
    stats = score(detectors, items, images, sign_classes, None)

    names = sorted({g for s in stats.values() for g in s}, key=lambda g: (g != "all", g in [n for *_, n in SIZES], g))
    print(f"{'clean images':22s}" + "".join(f"{m.name[:26]:>30s}" for m in args.models))
    for g in names:
        print(f"{g:22s}" + "".join(f"{cell(stats[m][g]):>20s} n={stats[m][g][1]:<6d}" for m in args.models))

    if args.corrupt:
        print(f"\n{'condition (all / Polish)':26s}" + "".join(f"{m.name[:26]:>34s}" for m in args.models))
        for kind in SCENE_CORRUPTIONS:
            s = score(detectors, items, images, sign_classes, kind)
            print(f"{kind:26s}" + "".join(f"{cell(s[m]['all']):>17s} {cell(s[m]['TROD-Polish12k']):>16s}"
                                          for m in args.models))


if __name__ == "__main__":
    main()
