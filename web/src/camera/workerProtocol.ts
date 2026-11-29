import type { ModelAssets, Provider } from '../ml/models';
import type { PipelineOptions, PipelineResult } from '../ml/pipeline';
import type { Size } from '../ml/letterbox';

export type WorkerRequest =
  | { type: 'init'; assets: ModelAssets; options: PipelineOptions; provider: Provider }
  | { type: 'frame'; bitmap: ImageBitmap; options: PipelineOptions; live: boolean; reset: boolean };

export interface WorkerResult extends Omit<PipelineResult, 'tracker'> {
  frame: Size;
  provider: Provider;
  memoryBytes: number | null;
}

export type WorkerResponse =
  { type: 'ready' } | { type: 'result'; result: WorkerResult } | { type: 'error'; message: string };

// Browser interpolation varies; only use it after a non-empty result matches the reference path.
export function resizeMatches(reference: PipelineResult, candidate: PipelineResult): boolean {
  return (
    reference.signs.some((sign) => sign.classes.length > 0) &&
    reference.detections === candidate.detections &&
    reference.signs.length === candidate.signs.length &&
    reference.signs.every((sign, index) => {
      const other = candidate.signs[index];
      return (
        Math.abs(sign.box.score - other.box.score) <= 0.02 &&
        (['x1', 'y1', 'x2', 'y2'] as const).every(
          (key) => Math.abs(sign.box[key] - other.box[key]) <= 0.01,
        ) &&
        sign.classes.length === other.classes.length &&
        sign.classes.every(
          (value, i) =>
            value.classId === other.classes[i].classId &&
            Math.abs(value.score - other.classes[i].score) <= 0.02,
        )
      );
    })
  );
}
