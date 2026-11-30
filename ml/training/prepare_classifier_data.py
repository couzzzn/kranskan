"""Build the classifier dataset (Polish sign codes) from the European Traffic Sign Collection and GTSRB.

ETSC: crops every annotated sign from real street scenes (7 datasets, 6 countries incl. Poland) and
adds `Unknown` samples from supplementary plates/panels and random background patches.
GTSRB: classic sign crops; train/val split by physical sign (track) so near-duplicates never leak.
Every crop gets a 10% margin, is resized to 96x96 RGB and mapped to codes via class_map.csv.
Left/right sign pairs (classes.csv `flip`) also get mirrored training copies.

Usage (from ml/):
    .venv-train\\Scripts\\python training\\prepare_classifier_data.py
"""
import argparse
import csv
import json
import zlib
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ML = HERE.parent
STORE = 96
MARGIN = 0.10
VAL_PERCENT = 15
MIN_SIDE = 12
UNKNOWN = "Unknown"


def crop_box(img: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> np.ndarray:
    mx, my = (x2 - x1) * MARGIN, (y2 - y1) * MARGIN
    h, w = img.shape[:2]
    patch = img[max(0, int(y1 - my)):min(h, int(y2 + my) + 1), max(0, int(x1 - mx)):min(w, int(x2 + mx) + 1)]
    return cv2.cvtColor(cv2.resize(patch, (STORE, STORE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def read_gt(csv_path: Path) -> list[dict]:
    with csv_path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter=";"))


def gtsrb(root: Path, test_gt: Path, mapping: dict):
    """Yields (split, code, source, image)."""
    def roi(path: Path, row: dict):
        return crop_box(cv2.imread(str(path)), *(float(row[k]) for k in ("Roi.X1", "Roi.Y1", "Roi.X2", "Roi.Y2")))

    for gt in sorted((root / "Final_Training" / "Images").glob("*/GT-*.csv")):
        for row in read_gt(gt):
            track, frame = row["Filename"].removesuffix(".ppm").split("_")
            # Tracks are ~30 near-identical frames of one sign; every 3rd keeps the variety, not the bulk.
            if int(frame) % 3:
                continue
            if code := mapping.get(("gtsrb", int(row["ClassId"]))):
                split = "val" if zlib.crc32(f"gtsrb/{row['ClassId']}/{track}".encode()) % 100 < VAL_PERCENT else "train"
                yield split, code, "gtsrb", roi(gt.parent / row["Filename"], row)
    for row in read_gt(test_gt):
        if code := mapping.get(("gtsrb", int(row["ClassId"]))):
            yield "test", code, "gtsrb", roi(root / "Final_Test" / "Images" / row["Filename"], row)


def etsc(root: Path, mapping: dict, background_every: int, rng: np.random.Generator):
    """Yields (split, code, source, image) for annotated signs and Unknown background patches."""
    for split in ("train", "val", "test"):
        images = root / "images" / split
        for line in (images / "metadata.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            img = cv2.imread(str(images / item["file_name"]))
            if img is None:
                continue
            h, w = img.shape[:2]
            source = "etsc-" + item["dataset"]
            # Metadata labels are 1-based (classes.xlsx); class_map.csv uses the 0-based YOLO ids.
            for (x1, y1, x2, y2), label in zip(item["bboxes"], item["labels"]):
                code = mapping.get(("etsc", label - 1))
                if code and min(x2 - x1, y2 - y1) >= MIN_SIDE:
                    yield split, code, source, crop_box(img, x1, y1, x2, y2)

            if background_every and rng.integers(background_every) == 0:
                side = int(rng.integers(24, max(25, min(160, w // 4, h // 4))))
                x, y = int(rng.integers(0, w - side)), int(rng.integers(0, h - side))
                if all(x + side <= bx1 or bx2 <= x or y + side <= by1 or by2 <= y for bx1, by1, bx2, by2 in item["bboxes"]):
                    yield split, UNKNOWN, source + "-background", crop_box(img, x, y, x + side, y + side)


def preview(images: np.ndarray, labels: np.ndarray, codes: list[str], out: Path, per: int = 10):
    cell = 40
    sheet = np.full((len(codes) * cell, 90 + per * cell, 3), 255, np.uint8)
    rng = np.random.default_rng(0)
    for i, code in enumerate(codes):
        idx = np.flatnonzero(labels == i)
        cv2.putText(sheet, code, (2, i * cell + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        for j, k in enumerate(rng.choice(idx, min(per, len(idx)), replace=False) if len(idx) else []):
            tile = cv2.resize(cv2.cvtColor(images[k], cv2.COLOR_RGB2BGR), (cell, cell))
            sheet[i * cell:(i + 1) * cell, 90 + j * cell:90 + (j + 1) * cell] = tile
    cv2.imwrite(str(out), sheet)


def main():
    raw = ML / "data" / "raw"
    p = argparse.ArgumentParser()
    p.add_argument("--gtsrb", type=Path, default=raw / "GTSRB")
    p.add_argument("--gtsrb-test-gt", type=Path, default=raw / "GT-final_test.csv")
    p.add_argument("--etsc", type=Path, default=raw / "etsc" / "etsc_yolo")
    p.add_argument("--background-every", type=int, default=3, help="One Unknown background patch per N scenes")
    p.add_argument("--out", type=Path, default=ML / "data" / "classification")
    p.add_argument("--min-train", type=int, default=25, help="Drop classes with fewer training samples")
    args = p.parse_args()

    with (HERE / "class_map.csv").open(encoding="utf-8") as f:
        mapping = {(r["dataset"], int(r["source_class"])): r["code"] for r in csv.DictReader(f)}
    with (HERE / "classes.csv").open(encoding="utf-8") as f:
        classes = list(csv.DictReader(f))
    all_codes = [r["code"] for r in classes]
    mirror = {r["code"]: r["flip"] for r in classes if r["flip"] not in ("", "sym")}

    rng = np.random.default_rng(0)
    rows = list(gtsrb(args.gtsrb, args.gtsrb_test_gt, mapping))
    rows += list(etsc(args.etsc, mapping, args.background_every, rng))
    # Left/right sign pairs: a mirrored A-4 is an A-3, so rare mirrored classes get training data.
    rows += [("train", mirror[code], src + "-mirror", img[:, ::-1].copy())
             for split, code, src, img in list(rows) if split == "train" and code in mirror]
    train_counts = Counter(code for split, code, _, _ in rows if split == "train")
    codes = [c for c in all_codes if train_counts[c] >= args.min_train]
    dropped = [f"{c} ({train_counts[c]})" for c in all_codes if c not in codes]
    index = {c: i for i, c in enumerate(codes)}

    args.out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        part = [(code, src, img) for s, code, src, img in rows if s == split and code in index]
        images = np.stack([img for _, _, img in part])
        labels = np.array([index[code] for code, _, _ in part], np.int32)
        sources = np.array([src for _, src, _ in part])
        np.savez(args.out / f"{split}.npz", images=images, labels=labels, sources=sources)
        print(f"{split}: {len(part)} images, sources {dict(Counter(sources.tolist()).most_common())}")
        if split == "train":
            preview(images, labels, codes, args.out / "preview_train.png")

    (args.out / "codes.txt").write_text("\n".join(codes) + "\n", encoding="utf-8")
    print(f"{len(codes)} classes; dropped (too few training samples): {', '.join(dropped) or 'none'}")


if __name__ == "__main__":
    main()
