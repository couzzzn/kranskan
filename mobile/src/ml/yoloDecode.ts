import type { ModelContract } from './contract';
import { undoLetterbox, type Detection, type Letterbox, type Size } from './letterbox';
import { descendingScore, nms } from './nms';

export function decodeYolo(
  raw: Float32Array,
  config: ModelContract['detector']['output'],
  threshold: number,
): Detection[] {
  'worklet';
  const [, rows, columns] = config.shape;
  const boxes: Detection[] = [];
  if (config.format === 'yolov10') {
    for (let row = 0; row < rows; row++) {
      const i = row * columns;
      if (raw[i + 4] > threshold) {
        boxes.push({
          x1: raw[i],
          y1: raw[i + 1],
          x2: raw[i + 2],
          y2: raw[i + 3],
          score: raw[i + 4],
        });
      }
    }
    return boxes;
  }
  for (let i = 0; i < columns; i++) {
    let score = raw[4 * columns + i];
    for (let row = 5; row < rows; row++) score = Math.max(score, raw[row * columns + i]);
    if (!(score > threshold)) continue;
    const cx = raw[i];
    const cy = raw[columns + i];
    const halfW = raw[2 * columns + i] / 2;
    const halfH = raw[3 * columns + i] / 2;
    boxes.push({
      x1: Math.fround(cx - halfW),
      y1: Math.fround(cy - halfH),
      x2: Math.fround(cx + halfW),
      y2: Math.fround(cy + halfH),
      score,
    });
  }
  return boxes;
}

export function postprocess(
  raw: Float32Array,
  config: ModelContract['detector']['output'],
  geometry: Letterbox,
  frame: Size,
  threshold: number,
  nmsIou: number,
): Detection[] {
  'worklet';
  const boxes = decodeYolo(raw, config, threshold);
  const ordered = config.format === 'yolov8' ? nms(boxes, nmsIou) : descendingScore(boxes);
  return ordered.map((box) => undoLetterbox(box, geometry, frame));
}
