import { loadModelSessions, type ModelAssets, type ModelSessions } from '../ml/models';
import { runPipeline, type PipelineBuffers } from '../ml/pipeline';
import type { RgbImage } from '../ml/pixels';
import type { TrackerState } from '../ml/tracker';
import { resizeMatches, type WorkerRequest, type WorkerResponse } from './workerProtocol';

const scope = globalThis as unknown as {
  onmessage: (event: MessageEvent<WorkerRequest>) => void;
  postMessage: (message: WorkerResponse) => void;
};
let assets: ModelAssets;
let sessions: ModelSessions;
let tracker: TrackerState = { nextId: 1, tracks: [] };
let pixels = new Uint8Array(0);
let buffers: PipelineBuffers;
let nativeResize: boolean | undefined;
const source = new OffscreenCanvas(1, 1);
const detector = new OffscreenCanvas(1, 1);
const crop = new OffscreenCanvas(1, 1);
function context(canvas: OffscreenCanvas) {
  const result = canvas.getContext('2d', { willReadFrequently: true });
  if (!result) throw new Error('OffscreenCanvas unavailable');
  return result;
}
const sourceContext = context(source);
const detectorContext = context(detector);
const cropContext = context(crop);

function tensor(
  canvas: OffscreenCanvas,
  ctx: OffscreenCanvasRenderingContext2D,
  out: Float32Array,
  bgr: boolean,
) {
  const rgba = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    out[j] = rgba[i + (bgr ? 2 : 0)] / 255;
    out[j + 1] = rgba[i + 1] / 255;
    out[j + 2] = rgba[i + (bgr ? 0 : 2)] / 255;
  }
  return out;
}

async function process(message: WorkerRequest) {
  if (message.type === 'init') {
    assets = message.assets;
    sessions = await loadModelSessions(assets, message.options.variant, message.provider);
    const { detector: d, classifier: c } = assets.contract;
    detector.width = detector.height = d.input.shape[1];
    crop.width = c.input.shape[2];
    crop.height = c.input.shape[1];
    buffers = {
      detector: new Float32Array(detector.width * detector.height * 3),
      crop: new Float32Array(crop.width * crop.height * 3),
      quantized: new Int8Array(crop.width * crop.height * 3),
    };
    scope.postMessage({ type: 'ready' });
    return;
  }
  const { bitmap, options, live, reset } = message;
  const started = performance.now();
  try {
    if (reset) tracker = { nextId: 1, tracks: [] };
    const frame: RgbImage = { width: bitmap.width, height: bitmap.height, pixels };
    if (nativeResize !== true) {
      if (source.width !== bitmap.width) source.width = bitmap.width;
      if (source.height !== bitmap.height) source.height = bitmap.height;
      sourceContext.drawImage(bitmap, 0, 0);
      const rgba = sourceContext.getImageData(0, 0, bitmap.width, bitmap.height).data;
      if (pixels.length !== bitmap.width * bitmap.height * 3)
        pixels = new Uint8Array(bitmap.width * bitmap.height * 3);
      for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
        pixels[j] = rgba[i];
        pixels[j + 1] = rgba[i + 1];
        pixels[j + 2] = rgba[i + 2];
      }
      frame.pixels = pixels;
    }
    const browserBuffers: PipelineBuffers = {
      ...buffers,
      letterbox: (geometry) => {
        const pad = assets.contract.detector.input.letterbox_pad_value;
        detectorContext.fillStyle = `rgb(${pad}, ${pad}, ${pad})`;
        detectorContext.fillRect(0, 0, detector.width, detector.height);
        detectorContext.drawImage(
          bitmap,
          0,
          0,
          bitmap.width,
          bitmap.height,
          geometry.padX,
          geometry.padY,
          geometry.width,
          geometry.height,
        );
        return tensor(
          detector,
          detectorContext,
          buffers.detector,
          assets.contract.detector.input.channel_order === 'BGR',
        );
      },
      cropImage: (geometry) => {
        cropContext.drawImage(
          bitmap,
          geometry.x,
          geometry.y,
          geometry.width,
          geometry.height,
          0,
          0,
          crop.width,
          crop.height,
        );
        return tensor(
          crop,
          cropContext,
          buffers.crop,
          assets.contract.classifier.input.channel_order === 'BGR',
        );
      },
    };
    const run = (storage: PipelineBuffers) =>
      runPipeline(
        frame,
        assets.contract,
        assets.labels,
        options,
        sessions.detect,
        sessions.classifier,
        live ? tracker : null,
        () => performance.now(),
        started,
        storage,
      );
    let result;
    try {
      result = await run(nativeResize ? browserBuffers : buffers);
    } catch (error) {
      if (sessions.provider !== 'webgpu') throw error;
      await sessions.release();
      sessions = await loadModelSessions(assets, options.variant, 'wasm');
      result = await run(nativeResize ? browserBuffers : buffers);
    }
    if (nativeResize === undefined) {
      nativeResize = false;
      try {
        const candidate = await run(browserBuffers);
        nativeResize = resizeMatches(result, candidate);
        if (nativeResize) {
          result = candidate;
          pixels = new Uint8Array(0);
          source.width = source.height = 1;
        }
      } catch {
        // Keep the reference resize if this browser cannot run the canvas path.
      }
    }
    if (live && result.tracker) tracker = result.tracker;
    const { tracker: _tracker, ...output } = result;
    void _tracker;
    output.times.totalMs = performance.now() - started;
    const memory = (performance as Performance & { memory?: { usedJSHeapSize: number } }).memory;
    scope.postMessage({
      type: 'result',
      result: {
        ...output,
        frame: { width: bitmap.width, height: bitmap.height },
        provider: sessions.provider,
        memoryBytes: memory?.usedJSHeapSize ?? null,
      },
    });
  } finally {
    bitmap.close();
  }
}

scope.onmessage = ({ data }) => {
  void process(data).catch((error: unknown) =>
    scope.postMessage({
      type: 'error',
      message: error instanceof Error ? error.message : 'Recognition failed',
    }),
  );
};
