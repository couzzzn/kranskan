import { reportCsv, summarize, type RunReport } from '../src/benchmark/metrics';
import { orientedSize, uprightRotation } from '../src/camera/geometry';
import { previewBox } from '../src/ui/previewGeometry';

test('rotates the native frame relative to the camera preview and swaps dimensions', () => {
  expect(uprightRotation('landscape-right', 'portrait')).toBe('90deg');
  expect(uprightRotation('landscape-right', 'landscape-right')).toBe('0deg');
  expect(uprightRotation('landscape-right', 'landscape-left')).toBe('180deg');
  expect(uprightRotation('portrait', 'landscape-right')).toBe('270deg');
  expect(orientedSize(1280, 720, '90deg')).toEqual({ width: 720, height: 1280 });
});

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
    platform: 'android',
    platformVersion: '35',
    contractVersion: 2,
    settings: {
      targetFps: 15,
      delegate: 'gpu',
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
      { elapsedMs: 250, detections: 2, delegate: 'nnapi', ...stageTimes },
      { elapsedMs: 750, detections: 3, delegate: 'nnapi', ...stageTimes, totalMs: 24 },
    ],
    telemetry: [
      {
        elapsedMs: 0,
        batteryLevel: 0.5,
        batteryTemperatureC: null,
        thermalState: 'nominal',
        memoryBytes: 2048,
        memoryKind: 'pss',
      },
    ],
  };
  const summary = summarize(report);
  expect(summary).toMatchObject({
    frames: 2,
    fps: 2,
    detectionsPerFrame: 2.5,
    delegates: ['nnapi'],
  });
  expect(summary.stages.at(-1)).toEqual({ stage: 'totalMs', p50Ms: 18, p95Ms: 24 });
  const csv = reportCsv(report);
  expect(csv).toContain('"summary"');
  expect(csv).toContain('"totalMs",18,24');
  expect(csv).toContain('"device"');
  expect(csv).toContain('2048,"pss",0.5,,"nominal"');
});
