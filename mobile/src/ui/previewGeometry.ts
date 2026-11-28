import type { Box, Size } from '../ml/letterbox';

export function previewBox(
  box: Box,
  frame: Size,
  view: Size,
  mirrored: boolean,
  mode: 'cover' | 'contain',
): Box {
  'worklet';
  const sx = view.width / frame.width;
  const sy = view.height / frame.height;
  const scale = mode === 'cover' ? Math.max(sx, sy) : Math.min(sx, sy);
  const width = frame.width * scale;
  const height = frame.height * scale;
  const x = (view.width - width) / 2;
  const y = (view.height - height) / 2;
  return {
    x1: x + (mirrored ? 1 - box.x2 : box.x1) * width,
    x2: x + (mirrored ? 1 - box.x1 : box.x2) * width,
    y1: y + box.y1 * height,
    y2: y + box.y2 * height,
  };
}
