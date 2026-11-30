"""Build a single-class ("sign") YOLO dataset from the European Traffic Sign Collection.

Hard-links the scene images (no extra disk space on the same drive) and writes YOLO labels for
every sign that maps to a Polish code or `Unknown`-free sign class. Supplementary plates and
direction panels are left unlabelled, so the detector learns to ignore them.

Usage (from ml/):
    .venv-train\\Scripts\\python training\\prepare_detector_data.py
"""
import argparse
import csv
import json
import os
import shutil
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
ML = HERE.parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--etsc", type=Path, default=ML / "data" / "raw" / "etsc" / "etsc_yolo")
    p.add_argument("--out", type=Path, default=ML / "data" / "detection")
    args = p.parse_args()

    with (HERE / "class_map.csv").open(encoding="utf-8") as f:
        sign_classes = {int(r["source_class"]) for r in csv.DictReader(f)
                        if r["dataset"] == "etsc" and r["code"] != "Unknown"}

    for split in ("train", "val", "test"):
        src = args.etsc / "images" / split
        count = boxes = 0
        for line in (src / "metadata.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            name = item["file_name"].replace("/", "_")
            image_out = args.out / "images" / split / name
            label_out = (args.out / "labels" / split / name).with_suffix(".txt")
            image_out.parent.mkdir(parents=True, exist_ok=True)
            label_out.parent.mkdir(parents=True, exist_ok=True)
            if not image_out.exists():
                try:
                    os.link(src / item["file_name"], image_out)
                except OSError:
                    shutil.copyfile(src / item["file_name"], image_out)
            h, w = cv2.imread(str(image_out)).shape[:2]
            # Metadata labels are 1-based (classes.xlsx); class_map.csv uses the 0-based YOLO ids.
            rows = [f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"
                    for (x1, y1, x2, y2), label in zip(item["bboxes"], item["labels"]) if label - 1 in sign_classes]
            label_out.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
            count, boxes = count + 1, boxes + len(rows)
        print(f"{split}: {count} images, {boxes} sign boxes")

    (args.out / "data.yaml").write_text(
        f"path: {args.out.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: sign\n",
        encoding="utf-8")


if __name__ == "__main__":
    main()
