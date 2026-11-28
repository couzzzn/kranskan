import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { validateContract } from '../src/ml/contract';
import { parseLabels } from '../src/ml/labels';
import { pipelineDefaults, runPipeline } from '../src/ml/pipeline';

const ml = path.resolve(__dirname, '../../ml');
const models = path.join(ml, 'models');
const labels = parseLabels(readFileSync(path.join(models, 'labels.txt'), 'utf8'));
const contract = validateContract(
  JSON.parse(readFileSync(path.join(models, 'model_contract.json'), 'utf8')),
  labels,
);

function python(mode: 'image' | 'infer', file: string, input?: ArrayBufferLike): Buffer {
  const windows = process.platform === 'win32';
  const localPython = path.join(ml, '.venv', windows ? 'Scripts/python.exe' : 'bin/python');
  const interpreter =
    process.env.KRANSKAN_PYTHON ??
    (existsSync(localPython) ? localPython : windows ? 'python' : 'python3');
  return execFileSync(
    interpreter,
    [path.join(__dirname, '../scripts/parity-inference.py'), mode, file],
    {
      input: input && Buffer.from(input),
      maxBuffer: 8 * 1024 * 1024,
    },
  );
}

test.each(['float', 'int8'] as const)(
  'real TFLite sample parity with the %s classifier',
  (variant) => {
    const raw = python('image', path.join(ml, 'samples/synthetic_scene.png'));
    const frame = {
      width: raw.readUInt32LE(0),
      height: raw.readUInt32LE(4),
      pixels: raw.subarray(8),
    };
    const asFloat32 = (bytes: Buffer) => new Float32Array(Uint8Array.from(bytes).buffer);
    const detect = (input: Float32Array) =>
      asFloat32(python('infer', path.join(models, contract.detector.file), input.buffer));
    const classifier =
      variant === 'float'
        ? {
            variant,
            run: (input: Float32Array) =>
              asFloat32(python('infer', path.join(models, contract.classifier.file), input.buffer)),
          }
        : {
            variant,
            run: (input: Int8Array) =>
              new Int8Array(
                Uint8Array.from(
                  python('infer', path.join(models, contract.classifier.file_int8), input.buffer),
                ).buffer,
              ),
          };
    const result = runPipeline(
      frame,
      contract,
      labels,
      { ...pipelineDefaults(contract), variant },
      detect,
      classifier,
      null,
      Date.now,
    );
    const expected: {
      signs: {
        label: string;
        class_id: number;
        detection_score: number;
        class_score: number;
        box: number[];
      }[];
    } = JSON.parse(readFileSync(path.join(ml, 'samples/synthetic_scene.expected.json'), 'utf8'));

    expect(result.signs.map((sign) => sign.classes[0]?.label)).toEqual(
      expected.signs.map((sign) => sign.label),
    );
    result.signs.forEach(({ box, classes }, index) => {
      const gold = expected.signs[index];
      expect(classes[0].classId).toBe(gold.class_id);
      [box.x1, box.y1, box.x2, box.y2].forEach((coord, i) => {
        expect(Math.abs(coord - gold.box[i])).toBeLessThanOrEqual(0.01);
      });
      expect(Math.abs(box.score - gold.detection_score)).toBeLessThanOrEqual(0.02);
      expect(Math.abs(classes[0].score - gold.class_score)).toBeLessThanOrEqual(0.02);
    });
  },
  20_000,
);
