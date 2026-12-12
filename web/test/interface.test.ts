import { reportCsv, summarize, type RunReport } from '../src/benchmark/metrics';
import { expect, test } from 'vitest';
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

test('benchmarks summarize wall-time FPS and retain raw frames, percentiles and device samples in CSV', () => {
  const stageTimes = { resizeMs: 3, detectorMs: 4, decodeMs: 5, classifierMs: 6, totalMs: 18 };
  const report: RunReport = {
    schemaVersion: 1,
    status: 'complete',
    startedAt: '2026-11-28T09:00:00.000Z',
    durationMs: 1000,
    plannedMs: 1000,
    platform: 'web',
    platformVersion: '35',
    contractVersion: 2,
    settings: {
      targetFps: 15,
      provider: 'webgpu',
      speech: false,
      language: 'system',
      debug: false,
      variant: 'int8',
      detectionThreshold: 0.25,
      classificationThreshold: 0,
      nmsIou: 0.25,
      topK: 1,
      maxCrops: 3,
    },
    frames: [
      { elapsedMs: 250, detections: 2, provider: 'wasm', ...stageTimes },
      { elapsedMs: 750, detections: 3, provider: 'wasm', ...stageTimes, totalMs: 24 },
    ],
    telemetry: [
      {
        elapsedMs: 0,
        batteryLevel: 0.5,
        batteryTemperatureC: null,
        thermalState: null,
        memoryBytes: 2048,
        memoryKind: 'jsHeap',
      },
    ],
  };
  const summary = summarize(report);
  expect(summary).toMatchObject({
    frames: 2,
    fps: 2,
    detectionsPerFrame: 2.5,
    providers: ['wasm'],
  });
  expect(summary.stages.at(-1)).toEqual({ stage: 'totalMs', p50Ms: 18, p95Ms: 24 });
  const csv = reportCsv(report);
  expect(csv).toContain('"summary"');
  expect(csv).toContain('"totalMs",18,24');
  expect(csv).toContain('"device"');
  expect(csv).toContain('2048,"jsHeap",0.5,,');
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
