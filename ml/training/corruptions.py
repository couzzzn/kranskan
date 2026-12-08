"""Fixed, reproducible image corruptions for robustness evaluation (blur, weather, low light, bent signs).

Training uses random versions of these effects (train_classifier.py / train_detector.py); evaluation uses
these fixed strengths so before/after numbers are comparable.
"""
import os

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import albumentations as A  # noqa: E402
import numpy as np  # noqa: E402

# `pixels` = blur strength in pixels of the image the corruption is applied to.
KINDS = ("motion_blur", "defocus", "fog", "rain", "snow", "dark", "jpeg", "warp")


def corruption(kind: str, pixels: int = 9) -> A.BasicTransform:
    odd = pixels | 1
    return {
        "motion_blur": A.MotionBlur(blur_limit=(odd, odd), p=1),
        "defocus": A.Defocus(radius=(max(1, pixels // 3), max(1, pixels // 3)), p=1),
        "fog": A.RandomFog(fog_coef_range=(0.35, 0.35), p=1),
        "rain": A.RandomRain(p=1),
        "snow": A.RandomSnow(snow_point_range=(0.15, 0.15), brightness_coeff=1.5, method="texture", p=1),
        # Gamma dims like dusk without crushing dark road/sky regions to pure black.
        "dark": A.RandomGamma(gamma_limit=(220, 220), p=1),
        "jpeg": A.ImageCompression(quality_range=(15, 15), p=1),
        # A physically bent or slightly crumpled sign; geometry-only, so evaluate it on classifier crops.
        "warp": A.GridDistortion(num_steps=4, distort_limit=(0.3, 0.3), p=1),
    }[kind]


def apply(image: np.ndarray, kind: str, seed: int, pixels: int = 9) -> np.ndarray:
    transform = corruption(kind, pixels)
    transform.set_random_seed(seed)
    return transform(image=image)["image"]
