import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { expect } from 'vitest';
import { validateContract } from '../src/ml/contract';
import { parseLabels } from '../src/ml/labels';
import type { PipelineResult } from '../src/ml/pipeline';

const ml = fileURLToPath(new URL('../../ml', import.meta.url));
export const models = path.join(ml, 'models');
export const labels = parseLabels(readFileSync(path.join(models, 'labels.txt'), 'utf8'));
export const contract = validateContract(
  JSON.parse(readFileSync(path.join(models, 'model_contract.json'), 'utf8')),
  labels,
);

export function python(mode: 'image' | 'infer', file: string, input?: ArrayBufferLike): Buffer {
  const windows = process.platform === 'win32';
  const localPython = path.join(ml, '.venv', windows ? 'Scripts/python.exe' : 'bin/python');
  const interpreter =
    process.env.KRANSKAN_PYTHON ??
    (existsSync(localPython) ? localPython : windows ? 'python' : 'python3');
  return execFileSync(
    interpreter,
    [fileURLToPath(new URL('../scripts/parity-inference.py', import.meta.url)), mode, file],
    {
      input: input && Buffer.from(input),
      maxBuffer: 8 * 1024 * 1024,
    },
  );
}

export function sampleFrame() {
  const raw = python('image', path.join(ml, 'samples/synthetic_scene.png'));
  return {
    width: raw.readUInt32LE(0),
    height: raw.readUInt32LE(4),
    pixels: raw.subarray(8),
  };
}

// INT8 quantization shifts classifier scores by a few hundredths versus the float reference.
export function expectParity(result: PipelineResult, classScoreTolerance = 0.02) {
  const expected: {
    signs: {
      label: string;
      class_id: number;
      detection_score: number;
      class_score: number;
      box: number[];
    }[];
  } = JSON.parse(readFileSync(path.join(ml, 'samples/synthetic_scene.expected.json'), 'utf8'));

  // The app orders results by sign priority, Python by detection score; compare as sets.
  expect(result.signs.map((sign) => sign.classes[0]?.label).sort()).toEqual(
    expected.signs.map((sign) => sign.label).sort(),
  );
  result.signs.forEach(({ box, classes }) => {
    const gold = expected.signs.find((sign) => sign.label === classes[0].label)!;
    expect(classes[0].classId).toBe(gold.class_id);
    [box.x1, box.y1, box.x2, box.y2].forEach((coord, i) => {
      expect(Math.abs(coord - gold.box[i])).toBeLessThanOrEqual(0.01);
    });
    expect(Math.abs(box.score - gold.detection_score)).toBeLessThanOrEqual(0.02);
    expect(Math.abs(classes[0].score - gold.class_score)).toBeLessThanOrEqual(classScoreTolerance);
  });
}
