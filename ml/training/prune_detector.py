"""L1-unstructured pruning of a trained YOLO detector, with mAP before and after.

Usage:
    python prune_detector.py runs/detect/sign_detector_yolov8/weights/best.pt --data path/to/data.yaml
"""
import argparse

import torch
import torch.nn.utils.prune as prune
from ultralytics import YOLO


def prune_model(model, amount=0.50):
    for _, module in model.named_modules():
        if isinstance(module, torch.nn.Conv2d):
            prune.l1_unstructured(module, name="weight", amount=amount)
            prune.remove(module, "weight")
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("weights", help="Trained .pt weights")
    parser.add_argument("--data", required=True, help="Dataset data.yaml used for validation")
    parser.add_argument("--amount", type=float, default=0.50, help="Fraction of conv weights to prune")
    parser.add_argument("--out", help="Output path (default: <weights>_pruned.pt)")
    args = parser.parse_args()

    out = args.out or args.weights.replace(".pt", "_pruned.pt")

    model = YOLO(args.weights)
    print(f"mAP50-95 before: {model.val(data=args.data).box.map}")

    model.model = prune_model(model.model, amount=args.amount)
    model.save(out)
    print(f"Pruned model saved to {out}")

    print(f"mAP50-95 after: {YOLO(out).val(data=args.data).box.map}")


if __name__ == "__main__":
    main()
