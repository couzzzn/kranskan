"""Train the single-class road sign detector (YOLOv8n, COCO-pretrained) and export it to TFLite.

YOLOv8n keeps the detector output format of model_contract.json ([1, 5, 8400], normalized cx/cy/w/h/score),
so the app and the Python pipeline work unchanged. On a CPU-only laptop one epoch takes a long time;
use a GPU (e.g. Colab: `--device 0`) for full runs.

Ultralytics cannot export TFLite on Windows, so the export goes ONNX -> (scale boxes to 0..1) -> onnx2tf,
running onnx2tf from the export environment (.venv-export, see requirements-export.txt).

Usage (from ml/):
    .venv-train\\Scripts\\python training\\prepare_detector_data.py      # once
    .venv-train\\Scripts\\python training\\train_detector.py [--epochs 40] [--device cpu|0]
    .venv-train\\Scripts\\python training\\train_detector.py --export-only training\\runs\\sign_detector\\weights\\best.pt
On Colab use training/detector_etsc_colab.ipynb (trains with --no-export), then run --export-only here.
"""
import argparse
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ML = HERE.parent
CALIBRATION = "calibration_image_sample_data_20x128x128x3_float32.npy"


# Float32 on purpose: full INT8 cut test recall from 87% to 39%, and in onnxruntime-web (the app) the float
# model is already faster than the previous INT8 detector.
def robust_augmentations() -> list:
    """Pixel-level weather/blur/low-light effects; geometry (tilt, shear, perspective) is set in train()."""
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    import albumentations as A

    return [
        A.OneOf([A.MotionBlur(blur_limit=(3, 11)), A.GaussianBlur(blur_limit=(3, 7)), A.Defocus(radius=(1, 3))],
                p=0.35),
        A.OneOf([A.RandomFog(fog_coef_range=(0.1, 0.35)), A.RandomRain(),
                 A.RandomSnow(snow_point_range=(0.05, 0.15), brightness_coeff=1.5, method="texture")], p=0.2),
        A.RandomGamma(gamma_limit=(70, 220), p=0.3),
        A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.3),
        A.GaussNoise(std_range=(0.02, 0.07), p=0.2),
        A.Downscale(scale_range=(0.4, 0.8), p=0.15),
        A.ImageCompression(quality_range=(20, 90), p=0.3),
    ]


def export_tflite(weights: Path, imgsz: int) -> Path:
    import onnx
    from onnx import helper, numpy_helper
    from ultralytics import YOLO

    model = onnx.load(YOLO(str(weights)).export(format="onnx", imgsz=imgsz, opset=17, simplify=True))
    # Ultralytics ONNX boxes are in input pixels; the contract expects cx, cy, w, h normalized to 0..1.
    # Scale the box branch before it joins the scores, so both share a 0..1 range in one tensor.
    output = model.graph.output[0]
    head = next(n for n in model.graph.node if output.name in n.output)
    assert head.op_type == "Concat", f"unexpected YOLO head: {head.op_type}"
    model.graph.initializer.append(numpy_helper.from_array(np.array(1.0 / imgsz, np.float32), "box_scale"))
    boxes = head.input[0]
    model.graph.node.insert(list(model.graph.node).index(head),
                            helper.make_node("Mul", [boxes, "box_scale"], [f"{boxes}_normalized"]))
    head.input[0] = f"{boxes}_normalized"
    scaled = weights.parent / "sign_detector_nchw.onnx"
    onnx.save(model, scaled)

    workdir = weights.parent / "tflite"
    workdir.mkdir(exist_ok=True)
    # onnx2tf loads this sample from the working directory instead of downloading it.
    shutil.copyfile(HERE / "calibration_20x128x128x3_float32.npy", workdir / CALIBRATION)
    subprocess.run([str(ML / ".venv-export" / "Scripts" / "python.exe"), "-m", "onnx2tf", "-i", str(scaled),
                    "-o", str(workdir), "-osd"], cwd=workdir, check=True)
    target = weights.parent / "sign_detector.tflite"
    shutil.copyfile(workdir / "sign_detector_nchw_float32.tflite", target)
    return target


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=ML / "data" / "detection" / "data.yaml")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="cpu")
    p.add_argument("--fraction", type=float, default=1.0, help="Fraction of training images per epoch")
    p.add_argument("--resume", type=Path, help="Resume from a last.pt checkpoint")
    p.add_argument("--export-only", type=Path, help="Skip training; export these weights")
    p.add_argument("--no-export", action="store_true", help="Train only (e.g. on Colab); export locally later")
    p.add_argument("--name", default="sign_detector")
    p.add_argument("--project", type=Path, default=HERE / "runs", help="Where runs/checkpoints are saved")
    p.add_argument("--weights", default="yolov8n.pt",
                   help="Start weights: yolov8n.pt (COCO) or models/sign_detector.pt to fine-tune the current detector")
    p.add_argument("--robust", action="store_true",
                   help="Blur/weather/low-light augmentations + stronger tilt/shear/perspective, lower LR")
    args = p.parse_args()

    if args.export_only:
        print(f"TFLite: {export_tflite(args.export_only.resolve(), args.imgsz)}")
        return

    if args.device == "cpu":
        os.environ.setdefault("OMP_NUM_THREADS", str(os.cpu_count()))
    import torch
    from ultralytics import YOLO
    if args.device == "cpu":
        torch.set_num_threads(os.cpu_count())

    model = YOLO(str(args.resume) if args.resume else args.weights)
    # Fine-tuning an already good detector: lower LR and short warmup so it adapts rather than relearns.
    robust = dict(augmentations=robust_augmentations(), degrees=8.0, shear=4.0, perspective=0.0007,
                  lr0=0.002, warmup_epochs=1.0) if args.robust else dict(degrees=3.0)
    model.train(
        data=str(args.data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=args.device,
        fraction=args.fraction, workers=8, patience=10, cos_lr=True, close_mosaic=5, single_cls=True,
        # Signs are small and read left/right; flipping would teach mirrored arrows as normal.
        fliplr=0.0, scale=0.5, hsv_h=0.01, **robust,
        project=str(args.project), name=args.name, exist_ok=False, resume=bool(args.resume), plots=True)

    best = Path(model.trainer.best)
    if args.no_export:
        print(f"Best weights: {best}")
        return
    print(f"Best weights: {best}\nTFLite: {export_tflite(best, args.imgsz)}")


if __name__ == "__main__":
    main()
