export interface Box {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface Detection extends Box {
  score: number;
}

export interface Size {
  width: number;
  height: number;
}

export function roundEven(value: number): number {
  'worklet';
  const floor = Math.floor(value);
  return value - floor === 0.5 ? floor + (floor % 2) : Math.round(value);
}

export function clamp(value: number, min: number, max: number): number {
  'worklet';
  return Math.min(max, Math.max(min, value));
}

export function letterboxGeometry(frame: Size, size: number) {
  'worklet';
  const scale = Math.min(size / frame.width, size / frame.height);
  const width = Math.max(1, roundEven(frame.width * scale));
  const height = Math.max(1, roundEven(frame.height * scale));
  return {
    size,
    scale,
    width,
    height,
    padX: Math.floor((size - width) / 2),
    padY: Math.floor((size - height) / 2),
  };
}

export type Letterbox = ReturnType<typeof letterboxGeometry>;

export function undoLetterbox(box: Detection, lb: Letterbox, frame: Size): Detection {
  'worklet';
  const xScale = lb.scale * frame.width;
  const yScale = lb.scale * frame.height;
  return {
    x1: clamp((box.x1 * lb.size - lb.padX) / xScale, 0, 1),
    x2: clamp((box.x2 * lb.size - lb.padX) / xScale, 0, 1),
    y1: clamp((box.y1 * lb.size - lb.padY) / yScale, 0, 1),
    y2: clamp((box.y2 * lb.size - lb.padY) / yScale, 0, 1),
    score: box.score,
  };
}

export interface Crop extends Size {
  x: number;
  y: number;
}

export function cropGeometry(box: Box, frame: Size): Crop {
  'worklet';
  const x = Math.min(Math.floor(box.x1 * frame.width), frame.width - 1);
  const y = Math.min(Math.floor(box.y1 * frame.height), frame.height - 1);
  return {
    x,
    y,
    width: Math.max(Math.ceil(box.x2 * frame.width) - x, 1),
    height: Math.max(Math.ceil(box.y2 * frame.height) - y, 1),
  };
}
