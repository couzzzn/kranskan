import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { expect, test, vi } from 'vitest';
import { quantize, topClasses } from '../src/ml/classifier';
import { onnxFiles, validateContract, validateModel } from '../src/ml/contract';
import { parseLabels } from '../src/ml/labels';
import { cropGeometry, letterboxGeometry, undoLetterbox } from '../src/ml/letterbox';
import { nms } from '../src/ml/nms';
import { cropTensor } from '../src/ml/pixels';
import { trackDetections } from '../src/ml/tracker';
import { decodeYolo } from '../src/ml/yoloDecode';

const models = fileURLToPath(new URL('../../ml/models', import.meta.url));
const original = JSON.parse(readFileSync(path.join(models, 'model_contract.json'), 'utf8'));
const labels = parseLabels(readFileSync(path.join(models, 'labels.txt'), 'utf8'));
const box = { x1: 0.25, y1: 0.25, x2: 0.5, y2: 0.5, score: 0.8 };

test('recognition waits until the contract lists all three ONNX models', () => {
  const pending = structuredClone(original);
  delete pending.detector.file_onnx;
  delete pending.classifier.file_onnx;
  delete pending.classifier.file_int8_onnx;
  expect(onnxFiles(validateContract(pending, labels))).toBeNull();

  pending.detector.file_onnx = 'detector.onnx';
  pending.classifier.file_onnx = 'float.onnx';
  expect(onnxFiles(validateContract(pending, labels))).toBeNull();

  pending.classifier.file_int8_onnx = 'int8.onnx';
  expect(onnxFiles(validateContract(pending, labels))).toEqual({
    detector: 'detector.onnx',
    float: 'float.onnx',
    int8: 'int8.onnx',
  });
});

test('inverts portrait and landscape padding and clamps outside the image', () => {
  const landscape = { width: 1280, height: 720 };
  const portrait = { width: 720, height: 1280 };
  const full = { ...box, x1: 0, y1: 0, x2: 1, y2: 1 };
  const lb = letterboxGeometry(landscape, 640);
  expect(lb).toMatchObject({ width: 640, height: 360, padX: 0, padY: 140 });
  expect(undoLetterbox({ ...full, y1: 140 / 640, y2: 500 / 640 }, lb, landscape)).toEqual(full);
  expect(undoLetterbox(full, letterboxGeometry(portrait, 640), portrait)).toEqual(full);
  expect(letterboxGeometry({ width: 8, height: 5 }, 4).height).toBe(2);
  expect(cropGeometry({ x1: 1, y1: 1, x2: 1, y2: 1 }, portrait)).toEqual({
    x: 719,
    y: 1279,
    width: 1,
    height: 1,
  });
});

test('NMS orders by score, rejects IoU at the threshold, and resolves equal scores', () => {
  const overlapping = { ...box, x2: 0.75 };
  const distant = { ...box, x1: 0.8, x2: 0.95, score: 0.9 };
  expect(nms([], 0.25)).toEqual([]);
  expect(nms([box, overlapping, distant], 0.5)).toEqual([distant, overlapping]);
  expect(nms([box, overlapping, distant], 0.51)).toEqual([distant, overlapping, box]);
});

test('YOLOv8 uses the strongest class score and a strict cutoff', () => {
  const output = {
    ...validateContract(original, labels).detector.output,
    shape: [1, 6, 2],
  } as const;
  const raw = new Float32Array([
    0.5, 0.25, 0.5, 0.25, 0.5, 0.125, 0.5, 0.125, 0.125, 0.25, 0.75, 0.125,
  ]);
  expect(decodeYolo(raw, output, 0.25)).toEqual([{ ...box, x2: 0.75, y2: 0.75, score: 0.75 }]);
});

test('classifier crops use BGR and INT8 uses the contract scale and zero point', () => {
  const { classifier } = validateContract(original, labels);
  const frame = { pixels: new Uint8Array([255, 64, 0]), width: 1, height: 1 };
  const input = cropTensor(frame, { ...frame, x: 0, y: 0 }, frame, 'BGR');
  expect([...quantize(input, classifier.int8.input)]).toEqual([-128, -64, 127]);
  const out = topClasses(
    new Int8Array([127, -128, 0]),
    ['first', 'second', 'third'],
    2,
    0,
    classifier.int8.output,
  );
  expect(out).toEqual([
    { classId: 0, label: 'first', score: 255 / 256 },
    { classId: 2, label: 'third', score: 0.5 },
  ]);
});

test('tracker reuses crops, confirms a recurring box, smooths a flip, then expires it', () => {
  const classify = vi
    .fn()
    .mockReturnValueOnce([{ classId: 0, label: 'first', score: 0.95 }])
    .mockReturnValue([{ classId: 1, label: 'second', score: 0.8 }]);
  const initial = trackDetections({ nextId: 1, tracks: [] }, [box], 0, 1, classify);
  const second = trackDetections(initial.state, [box], 70, 1, classify);
  expect(initial.signs[0].confirmed).toBe(false);
  expect(second.signs[0]).toMatchObject({ id: 1, confirmed: true });
  expect(classify).toHaveBeenCalledTimes(1);
  const refreshed = trackDetections(second.state, [box], 360, 1, classify);
  expect(refreshed.signs[0].classes[0].label).toBe('first');
  const newTrack = trackDetections(refreshed.state, [box], 1100, 1, classify);
  expect(newTrack.signs[0]).toMatchObject({ id: 2, confirmed: false });
});

test('validates contract metadata and model shapes/dtypes at arbitrary class counts', () => {
  expect(() => validateContract({ ...original, version: 0 }, labels)).toThrow('version');
  expect(() => validateContract(original, labels.slice(1))).toThrow('label count');
  const altered = structuredClone(original);
  altered.classifier.output.shape = [1, 2];
  expect(validateContract(altered, ['A', 'B']).classifier.output.shape).toEqual([1, 2]);
  altered.classifier.int8.input.scale = 0;
  expect(() => validateContract(altered, ['A', 'B'])).toThrow('INT8 input scale');

  const spec = validateContract(original, labels).classifier;
  expect(() =>
    validateModel(
      {
        inputs: [{ shape: spec.input.shape, dataType: 'float32' }],
        outputs: [{ shape: spec.output.shape, dataType: 'int8' }],
      },
      'classifier',
      spec.input,
      spec.output,
    ),
  ).toThrow('classifier output: expected float32');
});

test('low confidence, invalid outputs and INT8 fallback produce Unknown instead of a forced class', () => {
  expect(topClasses(new Float32Array([0.44, 0.49]), ['Stop', 'Limit 50'], 1, 0.6)).toEqual([
    { classId: -1, label: 'Unknown', score: Math.fround(0.49) },
  ]);
  expect(topClasses(new Float32Array([NaN]), ['Stop'], 1, 0.6)[0].label).toBe('Unknown');
  expect(
    topClasses(
      new Int8Array([0]),
      ['Stop'],
      1,
      0.6,
      validateContract(original, labels).classifier.int8.output,
    )[0].label,
  ).toBe('Unknown');
});

test("the model's own Unknown class is reported as Unknown and never offered as an alternative", () => {
  const names = ['B-20 Stop', 'Unknown', 'B-2 Zakaz wjazdu'];
  expect(topClasses(new Float32Array([0.2, 0.7, 0.1]), names, 3, 0.05)).toEqual([
    { classId: -1, label: 'Unknown', score: Math.fround(0.7) },
  ]);
  expect(topClasses(new Float32Array([0.6, 0.3, 0.1]), names, 3, 0.05).map((c) => c.label)).toEqual(
    ['B-20 Stop', 'B-2 Zakaz wjazdu'],
  );
});
