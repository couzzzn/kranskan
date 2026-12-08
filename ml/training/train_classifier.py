"""Train the road sign classifier (MobileNetV3-Small, ImageNet-pretrained) on the prepared dataset.

Writes a run folder with the Keras model, float + INT8 TFLite, labels.txt and training history.
Install it into ml/models with install_classifier.py.

Usage (from ml/):
    .venv-train\\Scripts\\python training\\prepare_classifier_data.py   # once
    .venv-train\\Scripts\\python training\\train_classifier.py [--epochs 25]
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path

# Albumentations checks PyPI for updates on import, which hangs behind proxies.
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import albumentations as A  # noqa: E402
import cv2  # noqa: E402
import keras  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

HERE = Path(__file__).resolve().parent
ML = HERE.parent
SIZE = 80


def recolor_yellow(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Turn the white face of a warning sign yellow, like Polish A-series signs."""
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    face = (hsv[..., 1] < 60) & (hsv[..., 2] > 110)
    hsv[..., 0][face] = rng.integers(22, 30)
    hsv[..., 1][face] = rng.integers(130, 210)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def augmentations() -> A.Compose:
    # No horizontal flips (left/right signs differ) and only small hue shifts (colour carries meaning).
    return A.Compose([
        A.Affine(scale=(0.9, 1.15), translate_percent=(-0.06, 0.06), rotate=(-12, 12), shear=(-6, 6),
                 border_mode=cv2.BORDER_REFLECT_101, p=0.9),
        A.Perspective(scale=(0.02, 0.08), p=0.35),
        # Bent / dented / curved sign plates.
        A.OneOf([A.GridDistortion(num_steps=4, distort_limit=(-0.3, 0.3), border_mode=cv2.BORDER_REFLECT_101),
                 A.OpticalDistortion(distort_limit=(-0.3, 0.3), border_mode=cv2.BORDER_REFLECT_101),
                 A.ElasticTransform(alpha=20, sigma=6, border_mode=cv2.BORDER_REFLECT_101)], p=0.3),
        A.RandomBrightnessContrast(brightness_limit=(-0.35, 0.25), contrast_limit=0.35, p=0.8),
        A.RandomGamma(gamma_limit=(60, 220), p=0.4),
        A.HueSaturationValue(hue_shift_limit=6, sat_shift_limit=25, val_shift_limit=15, p=0.5),
        A.OneOf([A.MotionBlur(blur_limit=(3, 9)), A.GaussianBlur(blur_limit=(3, 7)), A.Defocus(radius=(1, 4))],
                p=0.45),
        A.OneOf([A.RandomFog(fog_coef_range=(0.1, 0.35)), A.RandomRain(drop_length=8),
                 A.RandomSnow(snow_point_range=(0.05, 0.15), brightness_coeff=1.5, method="texture")], p=0.2),
        A.Downscale(scale_range=(0.35, 0.8), p=0.25),
        A.GaussNoise(std_range=(0.02, 0.08), p=0.3),
        A.ImageCompression(quality_range=(35, 90), p=0.3),
        A.RandomShadow(p=0.15),
        A.CoarseDropout(num_holes_range=(1, 3), hole_height_range=(0.08, 0.2), hole_width_range=(0.08, 0.2), p=0.3),
        A.Resize(SIZE, SIZE, interpolation=cv2.INTER_AREA),
    ])


def to_input(images: np.ndarray) -> np.ndarray:
    """Same preprocessing as the app: stretch to SIZE x SIZE, RGB, pixel / 255."""
    return np.stack([cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA) for img in images]
                    ).astype(np.float32) / 255.0


class TrainSequence(keras.utils.PyDataset):
    def __init__(self, images, labels, yellow, num_classes, batch_size, seed=0, **kwargs):
        super().__init__(**kwargs)
        self.images, self.labels, self.yellow = images, labels, yellow
        self.num_classes, self.batch_size = num_classes, batch_size
        self.aug = augmentations()
        self.rng = np.random.default_rng(seed)
        self.order = self.rng.permutation(len(images))

    def __len__(self):
        return len(self.images) // self.batch_size

    def __getitem__(self, i):
        idx = self.order[i * self.batch_size:(i + 1) * self.batch_size]
        rng = np.random.default_rng((self.rng.integers(1 << 31), i))
        batch = []
        for k in idx:
            img = self.images[k]
            if self.yellow[k] and rng.random() < 0.5:
                img = recolor_yellow(img, rng)
            batch.append(self.aug(image=img)["image"])
        x = np.stack(batch).astype(np.float32) / 255.0
        return x, keras.utils.to_categorical(self.labels[idx], self.num_classes)

    def on_epoch_end(self):
        self.order = self.rng.permutation(len(self.images))


def build_model(num_classes: int) -> tuple[keras.Model, keras.Model]:
    base = keras.applications.MobileNetV3Small(
        input_shape=(SIZE, SIZE, 3), include_top=False, weights="imagenet",
        minimalistic=True, include_preprocessing=False, pooling="avg")
    inputs = keras.Input((SIZE, SIZE, 3))
    # Inputs are pixel / 255; MobileNetV3 without its preprocessing expects [-1, 1].
    x = keras.layers.Rescaling(2.0, offset=-1.0)(inputs)
    x = base(x)
    x = keras.layers.Dropout(0.2)(x)
    outputs = keras.layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs), base


def export_tflite(model: keras.Model, run: Path, calibration: np.ndarray) -> None:
    model.export(str(run / "saved_model"), format="tf_saved_model")
    converter = tf.lite.TFLiteConverter.from_saved_model(str(run / "saved_model"))
    (run / "sign_classifier.tflite").write_bytes(converter.convert())

    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: ([x[None]] for x in calibration)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    (run / "sign_classifier_int8.tflite").write_bytes(converter.convert())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=ML / "data" / "classification")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--warmup-epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()

    keras.utils.set_random_seed(42)
    codes = (args.data / "codes.txt").read_text(encoding="utf-8").split()
    with (HERE / "classes.csv").open(encoding="utf-8") as f:
        names = {r["code"]: r["name"] for r in csv.DictReader(f)}
    train, val = np.load(args.data / "train.npz"), np.load(args.data / "val.npz")
    x_val = to_input(val["images"])
    y_val = keras.utils.to_categorical(val["labels"], len(codes))

    counts = np.bincount(train["labels"], minlength=len(codes))
    weights = np.sqrt(counts.sum() / (len(codes) * counts))
    class_weight = dict(enumerate((weights / weights.mean()).tolist()))

    seq = TrainSequence(train["images"], train["labels"],
                        # Warning signs from other countries are white; Polish ones are already yellow.
                        yellow=np.isin(train["labels"], [i for i, c in enumerate(codes) if c.startswith("A-")])
                        & ~np.char.startswith(train["sources"].astype(str), "etsc-TROD"),
                        num_classes=len(codes), batch_size=args.batch_size,
                        workers=args.workers, use_multiprocessing=False, max_queue_size=16)

    run = HERE / "runs" / time.strftime("classifier-%Y%m%d-%H%M%S")
    run.mkdir(parents=True)
    model, base = build_model(len(codes))
    loss = keras.losses.CategoricalCrossentropy(label_smoothing=0.05)

    base.trainable = False
    model.compile(keras.optimizers.Adam(1e-3), loss, metrics=["accuracy"])
    warmup = model.fit(seq, validation_data=(x_val, y_val), epochs=args.warmup_epochs,
                       class_weight=class_weight, verbose=2)

    base.trainable = True
    steps = len(seq) * args.epochs
    schedule = keras.optimizers.schedules.CosineDecay(5e-4, steps, alpha=0.02)
    model.compile(keras.optimizers.AdamW(schedule, weight_decay=1e-4), loss, metrics=["accuracy"])
    finetune = model.fit(
        seq, validation_data=(x_val, y_val), epochs=args.epochs, class_weight=class_weight, verbose=2,
        callbacks=[keras.callbacks.EarlyStopping("val_accuracy", patience=6, restore_best_weights=True)])

    model.save(run / "model.keras")
    (run / "labels.txt").write_text("\n".join(f"{c} {names[c]}".strip() for c in codes) + "\n", encoding="utf-8")
    (run / "history.json").write_text(json.dumps({"warmup": warmup.history, "finetune": finetune.history},
                                                 indent=1), encoding="utf-8")
    export_tflite(model, run, x_val[np.random.default_rng(0).permutation(len(x_val))[:500]])
    print(f"Run saved to {run}")


if __name__ == "__main__":
    main()
