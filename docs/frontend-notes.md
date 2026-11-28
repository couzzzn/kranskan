# Frontend notes: integrating the sign recognition models

These notes are for the people building the mobile app. The backend owner keeps them up to date.

## What you get from the backend

All files are in [`ml/models/`](../ml/models/):

| File | Purpose |
|---|---|
| `sign_detector.tflite` | Finds signs in a frame (returns boxes only, one class: `sign`) |
| `sign_classifier.tflite` | Names a cropped sign (15 classes, float32) |
| `sign_classifier_int8.tflite` | Same classifier, INT8 quantized (4x smaller, slightly faster) |
| `*.onnx` (`file_onnx`, `file_int8_onnx` in the contract) | The same three models converted for the web app (`onnxruntime-web`). Identical NHWC shapes, dtypes, INT8 scales and pre/post-processing. Use `session.inputNames[0]` / `outputNames[0]` (tensor names end with `:0`). Outputs match TFLite within boxes ±0.01, scores ±0.02. |
| `labels.txt` | Class names, one per line, the line index is the `class_id` |
| `model_contract.json` | **Single source of truth** for shapes, normalization, thresholds |

Always read values (sizes, thresholds, channel order) from `model_contract.json` rather than
hard-coding them. When the backend retrains a model, the contract `version` is bumped.

> The current classes are a **placeholder** set (15 classes, not the Polish sign catalogue).
> The pipeline and the contract stay the same after retraining; only the label list and model files change.

## Pipeline per frame

```
camera frame (e.g. 1280x720)
  │
  ├─ 1. letterbox to 640x640 (keep aspect ratio, pad with gray 114), RGB, float32 / 255
  ├─ 2. run detector        -> Float32Array[1 * 5 * 8400]
  ├─ 3. decode + filter (score > 0.25) + NMS (IoU 0.25)
  ├─ 4. undo letterbox      -> boxes normalized 0..1 to the ORIGINAL frame
  ├─ 5. for each box (max 3 is enough):
  │       crop ORIGINAL frame -> resize 50x50 -> **BGR** float32 / 255 -> classifier
  │       -> Float32Array[15] softmax -> argmax -> labels[argmax]
  └─ 6. draw boxes + labels, update FPS/stats/history
```

### Gotchas (read these!)

1. **The classifier expects BGR, the detector expects RGB.** Feeding RGB into the classifier
   returns confident but wrong labels. A test in the backend guards this.
2. **Detector output is "channels-first"**: shape `[1, 5, 8400]`. Value `k` of candidate `i`
   is at `out[k * 8400 + i]`, where `k = 0..4` is `cx, cy, w, h, score`.
3. Detector coordinates are **normalized to the 640x640 letterboxed input**, not to the frame.
   You must undo the letterbox (step 4), otherwise boxes are shifted vertically on 16:9 frames.
4. Crop from the **original** frame (not the 640x640 input) for better classifier quality.
5. Camera frames on phones are often rotated (sensor orientation). Rotate to upright before step 1.
6. Don't run the models on every frame. Target 10–15 inferences/s while the preview runs at 30 FPS.
   Drop frames while the previous inference is still running.

## Reference code (TypeScript, platform-independent)

Pure functions, usable in React Native and in a browser. They mirror
[`ml/signrec/detector.py`](../ml/signrec/detector.py).

```ts
export type Box = { x1: number; y1: number; x2: number; y2: number; score: number };

export type Letterbox = { scale: number; padX: number; padY: number; size: number };

/** Geometry of the letterbox. Resize the frame to (newW, newH) and draw it at (padX, padY) on a 640x640 canvas filled with 114. */
export function letterboxGeometry(frameW: number, frameH: number, size = 640) {
  const scale = Math.min(size / frameW, size / frameH);
  const newW = Math.round(frameW * scale);
  const newH = Math.round(frameH * scale);
  return { scale, padX: Math.floor((size - newW) / 2), padY: Math.floor((size - newH) / 2), size, newW, newH };
}

/** Decode YOLOv8 output [1, 5, N] into boxes in letterboxed-input coordinates (0..1). */
export function decodeYolov8(out: Float32Array, numAnchors = 8400, scoreThreshold = 0.25): Box[] {
  const boxes: Box[] = [];
  for (let i = 0; i < numAnchors; i++) {
    const score = out[4 * numAnchors + i];
    if (score <= scoreThreshold) continue;
    const cx = out[i], cy = out[numAnchors + i];
    const w = out[2 * numAnchors + i], h = out[3 * numAnchors + i];
    boxes.push({ x1: cx - w / 2, y1: cy - h / 2, x2: cx + w / 2, y2: cy + h / 2, score });
  }
  return boxes;
}

function iou(a: Box, b: Box): number {
  const iw = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1));
  const ih = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
  const inter = iw * ih;
  const areaA = (a.x2 - a.x1) * (a.y2 - a.y1);
  const areaB = (b.x2 - b.x1) * (b.y2 - b.y1);
  return inter / (areaA + areaB - inter);
}

export function nms(boxes: Box[], iouThreshold = 0.25): Box[] {
  const sorted = [...boxes].sort((a, b) => b.score - a.score);
  const kept: Box[] = [];
  for (const box of sorted) {
    if (kept.every(k => iou(k, box) < iouThreshold)) kept.push(box);
  }
  return kept;
}

/** Map boxes from letterboxed-input coordinates to the original frame (normalized 0..1). */
export function undoLetterbox(boxes: Box[], lb: Letterbox, frameW: number, frameH: number): Box[] {
  const clamp = (v: number) => Math.min(1, Math.max(0, v));
  return boxes.map(b => ({
    x1: clamp((b.x1 * lb.size - lb.padX) / (lb.scale * frameW)),
    y1: clamp((b.y1 * lb.size - lb.padY) / (lb.scale * frameH)),
    x2: clamp((b.x2 * lb.size - lb.padX) / (lb.scale * frameW)),
    y2: clamp((b.y2 * lb.size - lb.padY) / (lb.scale * frameH)),
    score: b.score,
  }));
}

/** Convert RGBA pixels (e.g. canvas ImageData) to a float32 NHWC tensor. */
export function toTensor(rgba: Uint8ClampedArray | Uint8Array, order: 'RGB' | 'BGR'): Float32Array {
  const n = rgba.length / 4;
  const t = new Float32Array(n * 3);
  for (let p = 0; p < n; p++) {
    const r = rgba[p * 4] / 255, g = rgba[p * 4 + 1] / 255, b = rgba[p * 4 + 2] / 255;
    t[p * 3] = order === 'RGB' ? r : b;
    t[p * 3 + 1] = g;
    t[p * 3 + 2] = order === 'RGB' ? b : r;
  }
  return t;
}

export function argmax(probs: Float32Array): { classId: number; score: number } {
  let classId = 0;
  for (let i = 1; i < probs.length; i++) if (probs[i] > probs[classId]) classId = i;
  return { classId, score: probs[classId] };
}
```

## Result shape (what the UI should consume)

Same shape as the Python reference (`python -m signrec IMAGE`):

```json
{
  "signs": [
    { "box": [0.705, 0.211, 0.795, 0.369], "detection_score": 0.89,
      "class_id": 4, "label": "Stop", "class_score": 0.99 }
  ],
  "detect_ms": 72.6,
  "classify_ms": 4.5,
  "total_ms": 77.1
}
```

`box` is `[x1, y1, x2, y2]` normalized to the frame. To draw on a preview of size `W x H`
multiply by `W`/`H` (adjust for any cropping the preview applies, e.g. `resizeMode="cover"`).

## Checking your implementation (parity test)

1. Load [`ml/samples/synthetic_scene.png`](../ml/samples/synthetic_scene.png) as a frame in your app/test.
2. Compare your output with [`ml/samples/synthetic_scene.expected.json`](../ml/samples/synthetic_scene.expected.json):
   same labels in the same order, boxes within ~0.01, scores within ~0.02
   (small differences come from different resize implementations).
3. [`synthetic_scene.annotated.jpg`](../ml/samples/synthetic_scene.annotated.jpg) shows what it should look like.

## Platform options

### React Native (current plan in the project document)

- Camera: `react-native-vision-camera` with a frame processor.
- Inference: `react-native-fast-tflite` (loads `.tflite` directly; GPU delegates: CoreML on iOS, GPU/NNAPI on Android).
- Resize/convert: `vision-camera-resize-plugin` can output `float32` with `pixelFormat: 'rgb'` or `'bgr'`
  and supports cropping, which covers steps 1 and 5. Letterbox padding has to be added manually
  (or ask the backend to switch to plain "stretch" resizing; this needs a contract change).
- Load models as assets via `require('../ml/models/sign_detector.tflite')` (add `tflite` to Metro `assetExts`).

### Web app / home-screen PWA (alternative)

- Camera: `navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' } })`, HTTPS required,
  `<video playsinline muted autoplay>` on iOS.
- Frame access: draw the video onto a `canvas` (letterbox = `drawImage` with the computed rect), `getImageData` -> `toTensor`.
- Inference: `.tflite` in the browser is possible but limited. If we go this way, the backend will
  additionally export **ONNX** or **TF.js** models (Ultralytics and TensorFlow can export both)
  and the contract will get the extra file names.

## UI features requested in the project document

- Bounding box + label + confidence on the preview.
- FPS (inferences per second), time per frame (`detect_ms`, `classify_ms`, `total_ms`), number of detected signs.
- History of recognized signs. De-duplicate: the same label shouldn't be added/announced again within ~5 s.
- Optional audio feedback (text-to-speech of the label), using the same 5 s de-duplication.
- Stability: if boxes flicker, show a sign only after it has been seen in 2–3 consecutive inferences.

## Who to ask

Model input/output, thresholds, labels, new model versions: backend owner.
Run `cd ml; .venv\Scripts\python -m pytest` to confirm the models in the repo work as documented.
