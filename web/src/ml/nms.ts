import type { Box, Detection } from './letterbox';

export function iou(a: Box, b: Box): number {
  'worklet';
  const width = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1));
  const height = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
  const intersection = width * height;
  const union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - intersection;
  return union > 0 ? intersection / union : 0;
}

export function descendingScore(boxes: Detection[]): Detection[] {
  'worklet';
  // Python reverses the ascending argsort. Prefer later candidates on ties, deterministically.
  return boxes
    .map((box, index) => ({ box, index }))
    .sort((a, b) => b.box.score - a.box.score || b.index - a.index)
    .map(({ box }) => box);
}

export function nms(boxes: Detection[], threshold: number): Detection[] {
  'worklet';
  const kept: Detection[] = [];
  for (const box of descendingScore(boxes)) {
    if (kept.every((other) => iou(other, box) < threshold)) kept.push(box);
  }
  return kept;
}
