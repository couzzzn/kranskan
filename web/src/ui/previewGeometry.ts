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

export function placeBadge(box: Box, occupied: Box[], view: Size): Box | null {
  const size = 20;
  const step = size + 2;
  const columns = Math.floor(view.width / step);
  const rows = Math.floor(view.height / step);
  if (!columns || !rows) return null;
  const startColumn = Math.max(0, Math.min(columns - 1, Math.floor(box.x1 / step)));
  const startRow = Math.max(0, Math.min(rows - 1, Math.floor((box.y1 - step) / step)));
  for (let row = 0; row < rows; row++) {
    for (let column = 0; column < columns; column++) {
      const x1 = ((startColumn + column) % columns) * step;
      const y1 = ((startRow + row) % rows) * step;
      const badge = { x1, y1, x2: x1 + size, y2: y1 + size };
      if (
        occupied.every(
          (other) =>
            badge.x2 + 2 <= other.x1 ||
            badge.x1 >= other.x2 + 2 ||
            badge.y2 + 2 <= other.y1 ||
            badge.y1 >= other.y2 + 2,
        )
      )
        return badge;
    }
  }
  return null;
}
