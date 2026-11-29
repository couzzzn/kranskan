import { quantize, topClasses } from './classifier';
import type { ModelContract } from './contract';
import {
  cropGeometry,
  letterboxGeometry,
  type Detection,
  type Crop,
  type Letterbox,
} from './letterbox';
import { cropTensor, letterboxTensor, type RgbImage } from './pixels';
import { trackingSteps, type TrackerState, type TrackedSign } from './tracker';
import { compareSigns } from './signs';
import { postprocess } from './yoloDecode';

export type ModelVariant = 'float' | 'int8';

export interface PipelineOptions {
  detectionThreshold: number;
  nmsIou: number;
  classificationThreshold: number;
  topK: number;
  maxCrops: number;
  targetFps: number;
  variant: ModelVariant;
}

export interface StageTimes {
  resizeMs: number;
  detectorMs: number;
  decodeMs: number;
  classifierMs: number;
  totalMs: number;
}

export interface PipelineResult {
  signs: TrackedSign[];
  detections: number;
  times: StageTimes;
  tracker: TrackerState | null;
}

export function pipelineDefaults(contract: ModelContract): PipelineOptions {
  return {
    detectionThreshold: contract.detector.score_threshold,
    nmsIou: contract.detector.nms_iou_threshold,
    classificationThreshold: Math.max(0.6, contract.classifier.score_threshold),
    topK: contract.classifier.top_k,
    maxCrops: contract.classifier.max_crops,
    targetFps: 12,
    variant: 'float',
  };
}

type Infer<T extends Float32Array | Int8Array> = (input: T) => T | Promise<T>;

export type ClassifierInference =
  { variant: 'float'; run: Infer<Float32Array> } | { variant: 'int8'; run: Infer<Int8Array> };

export interface PipelineBuffers {
  detector: Float32Array;
  crop: Float32Array;
  quantized: Int8Array;
  letterbox?: (geometry: Letterbox) => Float32Array;
  cropImage?: (geometry: Crop) => Float32Array;
}

export async function runPipeline(
  frame: RgbImage,
  contract: ModelContract,
  labels: readonly string[],
  options: PipelineOptions,
  detect: Infer<Float32Array>,
  classifier: ClassifierInference,
  tracker: TrackerState | null,
  now: () => number,
  startedAt = now(),
  buffers?: PipelineBuffers,
): Promise<PipelineResult> {
  const geometry = letterboxGeometry(frame, contract.detector.input.shape[1]);
  const detectorInput =
    buffers?.letterbox?.(geometry) ??
    letterboxTensor(
      frame,
      geometry,
      contract.detector.input.letterbox_pad_value,
      contract.detector.input.channel_order,
      buffers?.detector,
    );
  const resized = now();
  const raw = await detect(detectorInput);
  const detected = now();
  const boxes = postprocess(
    raw,
    contract.detector.output,
    geometry,
    frame,
    options.detectionThreshold,
    options.nmsIou,
  );
  const decoded = now();

  const { input, int8 } = contract.classifier;
  const classify = async (box: Detection) => {
    const geometry = cropGeometry(box, frame);
    const crop =
      buffers?.cropImage?.(geometry) ??
      cropTensor(
        frame,
        geometry,
        {
          width: input.shape[2],
          height: input.shape[1],
        },
        input.channel_order,
        buffers?.crop,
      );
    return classifier.variant === 'int8'
      ? topClasses(
          await classifier.run(quantize(crop, int8.input, buffers?.quantized)),
          labels,
          options.topK,
          options.classificationThreshold,
          int8.output,
        )
      : topClasses(
          await classifier.run(crop),
          labels,
          options.topK,
          options.classificationThreshold,
        );
  };

  const candidates = boxes.slice(0, options.maxCrops);
  let tracked: { state: TrackerState | null; signs: TrackedSign[] };
  if (tracker) {
    // Confirmation must survive the frame interval after FPS throttling or slow inference.
    const steps = trackingSteps(
      tracker,
      candidates,
      startedAt,
      options.topK,
      Math.max(650, 2000 / options.targetFps, 2 * (decoded - startedAt)),
    );
    let step = steps.next();
    while (!step.done) step = steps.next(await classify(step.value));
    tracked = step.value;
  } else {
    tracked = { state: null, signs: [] };
    for (const [id, box] of candidates.entries()) {
      tracked.signs.push({ id, box, classes: await classify(box), confirmed: true });
    }
  }
  if (tracked.signs.length > 1) tracked.signs.sort(compareSigns);
  const ended = now();

  return {
    detections: boxes.length,
    signs: tracked.signs,
    tracker: tracked.state,
    times: {
      resizeMs: resized - startedAt,
      detectorMs: detected - resized,
      decodeMs: decoded - detected,
      classifierMs: ended - decoded,
      totalMs: ended - startedAt,
    },
  };
}
