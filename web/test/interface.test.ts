import { expect, test } from 'vitest';
import { holdSigns, type HeldSigns } from '../src/ml/tracker';
import { captionLines, placeLabel, previewBox } from '../src/ui/previewGeometry';

test('projects boxes in cover and contain mode with front camera mirroring', () => {
  const box = { x1: 0.25, y1: 0.25, x2: 0.375, y2: 0.5 };
  const frame = { width: 200, height: 100 };
  const view = { width: 100, height: 100 };
  expect(previewBox(box, frame, view, false, 'cover')).toEqual({ x1: 0, x2: 25, y1: 25, y2: 50 });
  expect(previewBox(box, frame, view, true, 'cover')).toEqual({ x1: 75, x2: 100, y1: 25, y2: 50 });
  expect(previewBox(box, frame, view, false, 'contain')).toEqual({
    x1: 25,
    x2: 37.5,
    y1: 37.5,
    y2: 50,
  });
});

test('recognized signs stay visible for 3 s after they were last seen', () => {
  const box = { x1: 0.1, y1: 0.1, x2: 0.2, y2: 0.2, score: 0.9 };
  const sign = (id: number, classId: number, label: string) => ({
    id,
    box,
    classes: [{ classId, label, score: 0.8 }],
    confirmed: true,
  });
  const held: HeldSigns = new Map();
  const labels = (now: number, signs: ReturnType<typeof sign>[]) =>
    holdSigns(held, signs, now).map((shown) => shown.classes[0].label);

  expect(labels(0, [sign(1, 36, 'B-20 Stop')])).toEqual(['B-20 Stop']);
  expect(labels(2999, [])).toEqual(['B-20 Stop']);
  expect(labels(2999, [sign(2, 30, 'B-2 Zakaz wjazdu')])).toEqual([
    'B-2 Zakaz wjazdu',
    'B-20 Stop',
  ]);
  // Same sign re-detected under a new track id is not shown twice.
  expect(labels(3500, [sign(3, 30, 'B-2 Zakaz wjazdu')])).toEqual(['B-2 Zakaz wjazdu']);
  expect(labels(6500, [sign(4, -1, 'Unknown')])).toEqual(['Unknown']);
  expect(labels(6600, [])).toEqual([]);
});

test('crowded sign badges stay inside the view and never cover each other', () => {
  const view = { width: 390, height: 220 };
  const occupied = [];
  for (let i = 0; i < 10; i++) {
    const badge = placeLabel({ x1: 380, y1: 210, x2: 390, y2: 220 }, occupied, view, {
      width: 20,
      height: 20,
    });
    expect(badge).not.toBeNull();
    if (!badge) throw new Error('Badge missing');
    expect(badge.x1).toBeGreaterThanOrEqual(0);
    expect(badge.y1).toBeGreaterThanOrEqual(0);
    expect(badge.x2).toBeLessThanOrEqual(view.width);
    expect(badge.y2).toBeLessThanOrEqual(view.height);
    for (const other of occupied)
      expect(
        badge.x2 <= other.x1 ||
          badge.x1 >= other.x2 ||
          badge.y2 <= other.y1 ||
          badge.y1 >= other.y2,
      ).toBe(true);
    occupied.push(badge);
  }
  expect(
    placeLabel(occupied[0], occupied, { width: 10, height: 10 }, { width: 20, height: 20 }),
  ).toBeNull();
  const tiny = { width: 22, height: 22 };
  expect(
    placeLabel(occupied[0], [{ x1: 0, y1: 0, x2: 20, y2: 20 }], tiny, { width: 20, height: 20 }),
  ).toBeNull();
});

test('captions wrap into two readable lines and handle long words without overflowing', () => {
  expect(captionLines('STOP · zatrzymaj się', 13)).toEqual(['STOP ·', 'zatrzymaj się']);
  const lines = captionLines('Zakaz wjazdu samochodów ciężarowych', 14);
  expect(lines).toHaveLength(2);
  expect(lines[1].endsWith('…')).toBe(true);
  expect(lines.every((line) => line.length <= 14)).toBe(true);
  expect(captionLines('Niebezpieczeństwo', 8).every((line) => line.length <= 8)).toBe(true);
});
