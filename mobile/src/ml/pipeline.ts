import { quantize, topClasses } from './classifier';
import type { ModelContract } from './contract';
import { cropGeometry, letterboxGeometry, type Detection } from './letterbox';
import { cropTensor, letterboxTensor, type RgbImage } from './pixels';
import { trackDetections, type TrackerState, type TrackedSign } from './tracker';
import { postprocess } from './yoloDecode';

export type ModelVariant = 'float' | 'int8';

export interface PipelineOptions {
  detectionThreshold: number;
  nmsIou: number;
  classificationThreshold: number;
  topK: number;
  maxCrops: number;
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
    classificationThreshold: contract.classifier.score_threshold,
    topK: contract.classifier.top_k,
    maxCrops: contract.classifier.max_crops,
    variant: 'float',
  };
}

type Infer<T extends Float32Array | Int8Array> = (input: T) => T;

export type ClassifierInference =
  { variant: 'float'; run: Infer<Float32Array> } | { variant: 'int8'; run: Infer<Int8Array> };

export function runPipeline(
  frame: RgbImage,
  contract: ModelContract,
  labels: readonly string[],
  options: PipelineOptions,
  detect: Infer<Float32Array>,
  classifier: ClassifierInference,
  tracker: TrackerState | null,
  now: () => number,
  startedAt = now(),
): PipelineResult {
  'worklet';
  const geometry = letterboxGeometry(frame, contract.detector.input.shape[1]);
  const detectorInput = letterboxTensor(
    frame,
    geometry,
    contract.detector.input.letterbox_pad_value,
    contract.detector.input.channel_order,
  );
  const resized = now();
  const raw = detect(detectorInput);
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
  const classify = (box: Detection) => {
    const crop = cropTensor(
      frame,
      cropGeometry(box, frame),
      {
        width: input.shape[2],
        height: input.shape[1],
      },
      input.channel_order,
    );
    return classifier.variant === 'int8'
      ? topClasses(
          classifier.run(quantize(crop, int8.input)),
          labels,
          options.topK,
          options.classificationThreshold,
          int8.output,
        )
      : topClasses(classifier.run(crop), labels, options.topK, options.classificationThreshold);
  };

  const candidates = boxes.slice(0, options.maxCrops);
  const tracked = tracker
    ? trackDetections(tracker, candidates, startedAt, options.topK, classify)
    : {
        state: null,
        signs: candidates.map((box, id) => ({ id, box, classes: classify(box), confirmed: true })),
      };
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
