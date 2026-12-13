import { expect, test } from 'vitest';
import { holdSigns, type HeldSigns } from '../src/ml/tracker';
import { previewBox } from '../src/ui/previewGeometry';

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
