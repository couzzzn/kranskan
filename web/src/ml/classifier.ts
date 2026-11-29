import type { QuantizedTensor } from './contract';
import { clamp, roundEven } from './letterbox';

export interface Classification {
  classId: number;
  label: string;
  score: number;
}

export function quantize(
  input: Float32Array,
  tensor: QuantizedTensor,
  out = new Int8Array(input.length),
): Int8Array {
  'worklet';
  for (let i = 0; i < input.length; i++) {
    const value = Math.fround(Math.fround(input[i] / tensor.scale) + tensor.zero_point);
    out[i] = clamp(roundEven(value), -128, 127);
  }
  return out;
}

export function topClasses(
  output: Float32Array | Int8Array,
  labels: readonly string[],
  topK: number,
  threshold: number,
  tensor?: QuantizedTensor,
): Classification[] {
  'worklet';
  const classes: Classification[] = [];
  let bestScore = 0;
  for (let classId = 0; classId < output.length; classId++) {
    const score = tensor
      ? Math.fround((output[classId] - tensor.zero_point) * tensor.scale)
      : output[classId];
    if (Number.isFinite(score)) bestScore = Math.max(bestScore, score);
    if (Number.isFinite(score) && score >= threshold)
      classes.push({ classId, label: labels[classId], score });
  }
  if (!classes.length) return [{ classId: -1, label: 'Unknown', score: bestScore }];
  return classes.sort((a, b) => b.score - a.score || a.classId - b.classId).slice(0, topK);
}
