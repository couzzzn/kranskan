"""Build the classifier dataset (Polish sign codes) from GTSRB and BelgiumTSC.

Crops each sign's ROI with a 10% margin, resizes to 72x72 RGB, maps source classes to the codes in
class_map.csv and writes train/val/test .npz files plus a preview sheet for a visual check.
Train/val are split by physical sign (GTSRB track / BTSD pole id), so near-duplicate frames never
end up on both sides. Left/right sign pairs (classes.csv `flip`) also get mirrored training copies.

Usage (from ml/):
    .venv-train\\Scripts\\python training\\prepare_classifier_data.py
"""
import argparse
import csv
import zlib
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ML = HERE.parent
STORE = 72
MARGIN = 0.10
VAL_PERCENT = 15


def read_gt(csv_path: Path) -> list[dict]:
    with csv_path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter=";"))


def crop(image_path: Path, row: dict) -> np.ndarray:
    img = cv2.imread(str(image_path))
    x1, y1, x2, y2 = (int(row[k]) for k in ("Roi.X1", "Roi.Y1", "Roi.X2", "Roi.Y2"))
    mx, my = round((x2 - x1) * MARGIN), round((y2 - y1) * MARGIN)
    h, w = img.shape[:2]
    img = img[max(0, y1 - my):min(h, y2 + my + 1), max(0, x1 - mx):min(w, x2 + mx + 1)]
    img = cv2.resize(img, (STORE, STORE), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def split_for(key: str) -> str:
    return "val" if zlib.crc32(key.encode()) % 100 < VAL_PERCENT else "train"


def collect(args, mapping: dict[tuple[str, int], str]):
    """Yields (split, code, source, image)."""
    for gt in sorted((args.gtsrb / "Final_Training" / "Images").glob("*/GT-*.csv")):
        for row in read_gt(gt):
            code = mapping.get(("gtsrb", int(row["ClassId"])))
            if code:
                track = row["Filename"].split("_")[0]
                yield split_for(f"gtsrb/{row['ClassId']}/{track}"), code, "gtsrb", crop(gt.parent / row["Filename"], row)

    for row in read_gt(args.gtsrb_test_gt):
        code = mapping.get(("gtsrb", int(row["ClassId"])))
        if code:
            yield "test", code, "gtsrb", crop(args.gtsrb / "Final_Test" / "Images" / row["Filename"], row)

    for folder, fixed_split in ((args.btsd_train, None), (args.btsd_test, "test")):
        for gt in sorted(folder.glob("*/GT-*.csv")):
            for row in read_gt(gt):
                code = mapping.get(("btsd", int(row["ClassId"])))
                if code:
                    pole = row["Filename"].split("_")[0]
                    split = fixed_split or split_for(f"btsd/{row['ClassId']}/{pole}")
                    yield split, code, "btsd", crop(gt.parent / row["Filename"], row)


def preview(images: np.ndarray, labels: np.ndarray, codes: list[str], out: Path, per: int = 8):
    cell = 40
    sheet = np.full((len(codes) * cell, 90 + per * cell, 3), 255, np.uint8)
    rng = np.random.default_rng(0)
    for i, code in enumerate(codes):
        idx = np.flatnonzero(labels == i)
        cv2.putText(sheet, code, (2, i * cell + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        for j, k in enumerate(rng.choice(idx, min(per, len(idx)), replace=False) if len(idx) else []):
            tile = cv2.resize(cv2.cvtColor(images[k], cv2.COLOR_RGB2BGR), (cell, cell))
            sheet[i * cell:(i + 1) * cell, 90 + j * cell:90 + (j + 1) * cell] = tile
    cv2.imwrite(str(out), sheet)


def main():
    raw = ML / "data" / "raw"
    p = argparse.ArgumentParser()
    p.add_argument("--gtsrb", type=Path, default=raw / "GTSRB")
    p.add_argument("--gtsrb-test-gt", type=Path, default=raw / "GT-final_test.csv")
    p.add_argument("--btsd-train", type=Path, default=raw / "Training")
    p.add_argument("--btsd-test", type=Path, default=raw / "Testing")
    p.add_argument("--out", type=Path, default=ML / "data" / "classification")
    p.add_argument("--min-train", type=int, default=25, help="Drop classes with fewer training samples")
    args = p.parse_args()

    with (HERE / "class_map.csv").open(encoding="utf-8") as f:
        mapping = {(r["dataset"], int(r["source_class"])): r["code"] for r in csv.DictReader(f)}
    with (HERE / "classes.csv").open(encoding="utf-8") as f:
        classes = list(csv.DictReader(f))
    all_codes = [r["code"] for r in classes]
    mirror = {r["code"]: r["flip"] for r in classes if r["flip"] not in ("", "sym")}

    rows = list(collect(args, mapping))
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
        np.savez_compressed(args.out / f"{split}.npz", images=images, labels=labels, sources=sources)
        print(f"{split}: {len(part)} images")
        if split == "train":
            preview(images, labels, codes, args.out / "preview_train.png")

    (args.out / "codes.txt").write_text("\n".join(codes) + "\n", encoding="utf-8")
    print(f"{len(codes)} classes; dropped (too few training samples): {', '.join(dropped) or 'none'}")


if __name__ == "__main__":
    main()
