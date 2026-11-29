"""Synthetic road sign images, so tests don't depend on external datasets. All images are BGR."""
import cv2
import numpy as np

RED = (0, 0, 200)
WHITE = (255, 255, 255)


def stop_sign(size: int = 200) -> np.ndarray:
    img = np.full((size, size, 3), 255, np.uint8)
    c, r = size // 2, int(size * 0.48)
    angles = np.pi / 8 + np.arange(8) * np.pi / 4
    pts = np.stack([c + r * np.cos(angles), c + r * np.sin(angles)], axis=1).astype(np.int32)
    cv2.fillPoly(img, [pts], RED)
    cv2.putText(img, "STOP", (int(size * 0.14), int(size * 0.6)), cv2.FONT_HERSHEY_SIMPLEX,
                size / 120, WHITE, max(2, size // 30))
    return img


def no_entry_sign(size: int = 200) -> np.ndarray:
    img = np.full((size, size, 3), 255, np.uint8)
    cv2.circle(img, (size // 2, size // 2), int(size * 0.48), RED, -1)
    cv2.rectangle(img, (int(size * 0.18), int(size * 0.42)), (int(size * 0.82), int(size * 0.58)), WHITE, -1)
    return img


# Ground-truth boxes in the scene, as (x1, y1, x2, y2) normalized to 1280x720.
SCENE_SIGNS = {
    "B-20 Stop": (900 / 1280, 150 / 720, 1020 / 1280, 270 / 720),
    "B-2 Zakaz wjazdu": (300 / 1280, 200 / 720, 390 / 1280, 290 / 720),
}


def road_scene() -> np.ndarray:
    """1280x720 frame (16:9, like a phone camera) with a stop sign and a no-entry sign."""
    scene = np.full((720, 1280, 3), (90, 140, 110), np.uint8)
    scene[300:] = (80, 80, 80)
    scene[150:270, 900:1020] = stop_sign(120)
    scene[200:290, 300:390] = no_entry_sign(90)
    cv2.line(scene, (960, 270), (960, 500), (60, 60, 60), 8)
    return scene
