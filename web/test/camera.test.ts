import { afterEach, expect, test, vi } from 'vitest';
import { drawPreview } from '../src/camera/preview';
import { adaptFrameRate } from '../src/camera/frameRate';
import { RecognitionClient } from '../src/camera/recognitionClient';
import {
  resizeMatches,
  type WorkerRequest,
  type WorkerResponse,
} from '../src/camera/workerProtocol';
import { defaultSettings, isIOS } from '../src/store/app';
import type { PipelineResult } from '../src/ml/pipeline';
import { contract, labels } from './parity-fixture';
import { onnxFiles } from '../src/ml/contract';

const options = defaultSettings(contract);
const assets = { contract, labels, files: onnxFiles(contract) };

class FakeWorker {
  static latest: FakeWorker;
  onmessage?: (event: { data: WorkerResponse }) => void;
  onerror?: (event: { preventDefault(): void; message: string }) => void;
  onmessageerror?: () => void;
  terminate = vi.fn();
  postMessage = vi.fn<(message: WorkerRequest, transfer: Transferable[]) => void>();
  constructor() {
    FakeWorker.latest = this;
  }
  reply(data: WorkerResponse) {
    this.onmessage?.({ data });
  }
}

afterEach(() => vi.unstubAllGlobals());

test('iPhone and iPad desktop mode use WASM at 5 FPS', () => {
  vi.stubGlobal('navigator', { userAgent: 'iPhone', platform: 'iPhone', maxTouchPoints: 5 });
  expect(defaultSettings(contract)).toMatchObject({ provider: 'wasm', targetFps: 5 });
  expect(
    isIOS({ userAgent: 'Macintosh', platform: 'MacIntel', maxTouchPoints: 5 } as Navigator),
  ).toBe(true);
  vi.stubGlobal('navigator', { userAgent: 'Windows', platform: 'Win32', maxTouchPoints: 0 });
  expect(defaultSettings(contract)).toMatchObject({ provider: 'webgpu', targetFps: 12 });
});

test('FPS falls after three consecutive slow frames and never below one', () => {
  let rate = { targetFps: 5, slowFrames: 0 };
  rate = adaptFrameRate(rate.targetFps, rate.slowFrames, 350);
  expect(rate).toEqual({ targetFps: 5, slowFrames: 1 });
  expect(adaptFrameRate(5, 1, 100).slowFrames).toBe(0);
  rate = adaptFrameRate(rate.targetFps, rate.slowFrames, 350);
  rate = adaptFrameRate(rate.targetFps, rate.slowFrames, 350);
  expect(rate).toEqual({ targetFps: 2, slowFrames: 0 });
  expect(adaptFrameRate(1, 2, 4000).targetFps).toBe(1);
});

test('worker transfers bitmaps, refuses concurrent work and cancels pending inference on stop', async () => {
  vi.stubGlobal('Worker', FakeWorker);
  const client = new RecognitionClient(assets, options, 'wasm');
  const worker = FakeWorker.latest;
  expect(worker.postMessage.mock.calls[0][0].type).toBe('init');
  worker.reply({ type: 'ready' });
  await client.ready;
  const bitmap = { close: vi.fn() } as unknown as ImageBitmap;
  const second = { close: vi.fn() } as unknown as ImageBitmap;
  const pending = client.analyze(bitmap, options, true, true);
  expect(worker.postMessage.mock.calls[1][1]).toEqual([bitmap]);
  await expect(client.analyze(second, options, true, false)).rejects.toThrow('busy');
  expect(second.close).toHaveBeenCalledOnce();
  client.close();
  await expect(pending).rejects.toThrow('stopped');
  expect(worker.terminate).toHaveBeenCalledOnce();
  expect(bitmap.close).toHaveBeenCalledOnce();
  await expect(client.analyze(second, options, true, false)).rejects.toThrow('stopped');
});

test('worker initialization and runtime failures reject rather than leaving the camera busy', async () => {
  vi.stubGlobal('Worker', FakeWorker);
  const client = new RecognitionClient(assets, options, 'wasm');
  FakeWorker.latest.reply({ type: 'error', message: 'Model unavailable' });
  await expect(client.ready).rejects.toThrow('Model unavailable');
  const next = new RecognitionClient(assets, options, 'wasm');
  FakeWorker.latest.reply({ type: 'ready' });
  await next.ready;
  const bitmap = { close: vi.fn() } as unknown as ImageBitmap;
  const pending = next.analyze(bitmap, options, false, true);
  FakeWorker.latest.onerror?.({ preventDefault() {}, message: 'Worker crashed' });
  await expect(pending).rejects.toThrow('Worker crashed');
  expect(bitmap.close).toHaveBeenCalledOnce();
});

test('canvas resize must match boxes, labels and scores; empty scenes cannot establish parity', () => {
  const reference: PipelineResult = {
    detections: 1,
    tracker: null,
    times: { resizeMs: 1, detectorMs: 2, decodeMs: 3, classifierMs: 4, totalMs: 10 },
    signs: [
      {
        id: 1,
        confirmed: true,
        box: { x1: 0.1, x2: 0.5, y1: 0.1, y2: 0.5, score: 0.9 },
        classes: [{ classId: 0, label: 'Stop', score: 0.9 }],
      },
    ],
  };
  const candidate = structuredClone(reference);
  candidate.signs[0].box.x1 += 0.009;
  candidate.signs[0].classes[0].score -= 0.019;
  expect(resizeMatches(reference, candidate)).toBe(true);
  candidate.signs[0].box.x1 += 0.002;
  expect(resizeMatches(reference, candidate)).toBe(false);
  candidate.signs[0].box.x1 = reference.signs[0].box.x1;
  candidate.signs[0].classes[0].score -= 0.002;
  expect(resizeMatches(reference, candidate)).toBe(false);
  candidate.signs[0].classes[0].classId = 1;
  expect(resizeMatches(reference, candidate)).toBe(false);
  expect(resizeMatches({ ...reference, signs: [] }, { ...reference, signs: [] })).toBe(false);
});

test('preview commits resized frames only after decoding succeeds and reuses the staging canvas', () => {
  const drawImage = vi.fn();
  const stageDraw = vi.fn();
  const buffer = { width: 300, height: 150, getContext: () => ({ drawImage: stageDraw }) };
  const createElement = vi.fn(() => buffer);
  const canvas = {
    width: 1280,
    height: 720,
    getContext: () => ({ drawImage }),
    ownerDocument: { createElement },
  } as unknown as HTMLCanvasElement;
  const landscape = { videoWidth: 1280, videoHeight: 720, readyState: 2 } as HTMLVideoElement;
  expect(drawPreview(landscape, canvas)).toBe(true);
  expect(drawImage).toHaveBeenLastCalledWith(landscape, 0, 0, 1280, 720);
  const portrait = { videoWidth: 720, videoHeight: 1280, readyState: 2 } as HTMLVideoElement;
  stageDraw.mockImplementationOnce(() => {
    throw new DOMException('Frame not ready', 'InvalidStateError');
  });
  expect(drawPreview(portrait, canvas)).toBe(false);
  expect([canvas.width, canvas.height]).toEqual([1280, 720]);
  expect(drawImage).toHaveBeenCalledTimes(1);
  expect(drawPreview(portrait, canvas)).toBe(true);
  expect([canvas.width, canvas.height]).toEqual([720, 1280]);
  expect(stageDraw).toHaveBeenLastCalledWith(portrait, 0, 0, 720, 1280);
  expect(drawImage).toHaveBeenLastCalledWith(buffer, 0, 0);
  expect(drawPreview(landscape, canvas)).toBe(true);
  expect(createElement).toHaveBeenCalledOnce();
  expect(drawPreview({ ...portrait, readyState: 0 } as HTMLVideoElement, canvas)).toBe(false);
  drawImage.mockImplementationOnce(() => {
    throw new DOMException('Frame not ready', 'InvalidStateError');
  });
  expect(drawPreview(landscape, canvas)).toBe(false);
  expect(drawPreview(landscape, canvas)).toBe(true);
});
