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

export function placeLabel(box: Box, occupied: Box[], view: Size, size: Size): Box | null {
  const stepX = size.width + 2;
  const stepY = size.height + 2;
  const columns = Math.floor(view.width / stepX);
  const rows = Math.floor(view.height / stepY);
  if (!columns || !rows) return null;
  const startColumn = Math.max(0, Math.min(columns - 1, Math.floor(box.x1 / stepX)));
  const startRow = Math.max(0, Math.min(rows - 1, Math.floor((box.y1 - stepY) / stepY)));
  for (let row = 0; row < rows; row++) {
    for (let column = 0; column < columns; column++) {
      const x1 = ((startColumn + column) % columns) * stepX;
      const y1 = ((startRow + row) % rows) * stepY;
      const badge = { x1, y1, x2: x1 + size.width, y2: y1 + size.height };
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

export function captionLines(text: string, maxCharacters: number): string[] {
  const lines: string[] = [];
  let line = '';
  for (let word of text.split(/\s+/)) {
    if (line && line.length + word.length + 1 > maxCharacters) {
      lines.push(line);
      line = '';
    }
    while (word.length > maxCharacters) {
      lines.push(word.slice(0, maxCharacters));
      word = word.slice(maxCharacters);
    }
    line += (line && word ? ' ' : '') + word;
  }
  if (line) lines.push(line);
  return lines.length > 2 ? [lines[0], lines[1].slice(0, maxCharacters - 1) + '…'] : lines;
}
