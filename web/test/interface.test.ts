import { expect, test } from 'vitest';
import { cycleSigns, type DetectionCycle } from '../src/ml/tracker';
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

test('each 5 s detection cycle shows up to n signs, then clears', () => {
  const box = { x1: 0.1, y1: 0.1, x2: 0.2, y2: 0.2, score: 0.9 };
  const sign = (id: number, classId: number, label: string, x1 = 0.1) => ({
    id,
    box: { ...box, x1 },
    classes: [{ classId, label, score: 0.8 }],
    confirmed: true,
  });
  const state: { cycle: DetectionCycle | null } = { cycle: null };
  const shown = (now: number, signs: ReturnType<typeof sign>[]) => {
    state.cycle = cycleSigns(state.cycle, signs, now, 2, 5000);
    return state.cycle.signs.map((kept) => kept.classes[0].label);
  };

  expect(shown(0, [sign(1, 36, 'B-20 Stop')])).toEqual(['B-20 Stop']);
  expect(shown(1000, [])).toEqual(['B-20 Stop']);
  expect(shown(1500, [sign(2, 30, 'B-2'), sign(3, 5, 'A-7')])).toEqual(['B-20 Stop', 'B-2']);
  // A captured sign keeps its label; its box follows the track (here re-detected under a new id).
  expect(shown(2000, [sign(5, 36, 'B-20 Stop', 0.3)])).toEqual(['B-20 Stop', 'B-2']);
  expect(state.cycle?.signs[0].box.x1).toBe(0.3);
  expect(shown(4999, [])).toEqual(['B-20 Stop', 'B-2']);
  expect(shown(5000, [sign(3, 5, 'A-7')])).toEqual(['A-7']);
  expect(shown(5100, [sign(9, -1, 'Unknown')])).toEqual(['A-7']);
  expect(shown(10000, [])).toEqual([]);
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
