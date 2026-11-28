export type TensorShape = readonly number[];

interface FloatTensor {
  shape: TensorShape;
  dtype: 'float32';
}

interface ImageInput extends FloatTensor {
  shape: readonly [1, number, number, 3];
  layout: 'NHWC';
  channel_order: 'RGB' | 'BGR';
  normalization: 'pixel / 255';
}

export interface QuantizedTensor {
  dtype: 'int8';
  scale: number;
  zero_point: number;
}

export interface ModelContract {
  version: number;
  detector: {
    file: string;
    file_onnx?: string;
    classes: readonly string[];
    input: ImageInput & { resize: 'letterbox'; letterbox_pad_value: number };
    output: FloatTensor & {
      shape: readonly [1, number, number];
      format: 'yolov8' | 'yolov10';
      coordinates: string;
    };
    score_threshold: number;
    nms_iou_threshold: number;
  };
  classifier: {
    file: string;
    file_onnx?: string;
    file_int8: string;
    file_int8_onnx?: string;
    labels_file: string;
    input: ImageInput & { resize: 'stretch' };
    output: FloatTensor & { shape: readonly [1, number]; activation: 'softmax' };
    int8: { input: QuantizedTensor; output: QuantizedTensor };
    score_threshold: number;
    top_k: number;
    max_crops: number;
  };
}

function check(ok: unknown, field: string): asserts ok {
  if (!ok) throw new Error(`Invalid model contract: ${field}`);
}

function record(value: unknown, field: string): Record<string, unknown> {
  check(typeof value === 'object' && value !== null && !Array.isArray(value), field);
  return value as Record<string, unknown>;
}

function integer(value: unknown, min: number, max: number): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= min && value <= max;
}

function shape(value: unknown, rank: number): value is TensorShape {
  return (
    Array.isArray(value) &&
    value.length === rank &&
    value.every((n) => integer(n, 1, Number.MAX_SAFE_INTEGER))
  );
}

function probability(value: unknown): boolean {
  return typeof value === 'number' && value >= 0 && value <= 1;
}

function matchesStrings(value: unknown, expected: string[]): boolean {
  return (
    Array.isArray(value) &&
    value.length === expected.length &&
    expected.every((name, index) => value[index] === name)
  );
}

function asset(value: unknown, extension: string): boolean {
  return typeof value === 'string' && /^[\w][\w.-]*$/.test(value) && value.endsWith(extension);
}

function imageInput(value: unknown, resize: string): void {
  const input = record(value, resize + ' input');
  check(
    shape(input.shape, 4) && input.shape[0] === 1 && input.shape[3] === 3,
    resize + ' input shape',
  );
  check(input.dtype === 'float32' && input.layout === 'NHWC', resize + ' input dtype/layout');
  check(input.channel_order === 'RGB' || input.channel_order === 'BGR', resize + ' channel order');
  check(
    input.normalization === 'pixel / 255' && input.resize === resize,
    resize + ' preprocessing',
  );
  if (resize === 'letterbox') {
    check(input.shape[1] === input.shape[2], 'letterbox input must be square');
    check(integer(input.letterbox_pad_value, 0, 255), 'letterbox pad value');
  }
}

function quantization(value: unknown, field: string): void {
  const tensor = record(value, field);
  check(tensor.dtype === 'int8', field + ' dtype');
  check(
    typeof tensor.scale === 'number' && Number.isFinite(tensor.scale) && tensor.scale > 0,
    field + ' scale',
  );
  check(integer(tensor.zero_point, -128, 127), field + ' zero point');
}

export function validateContract(value: unknown, labels: readonly string[]): ModelContract {
  const root = record(value, 'root');
  check(integer(root.version, 1, Number.MAX_SAFE_INTEGER), 'version');

  const detector = record(root.detector, 'detector');
  check(asset(detector.file, '.tflite'), 'detector filename');
  check(
    detector.file_onnx === undefined || asset(detector.file_onnx, '.onnx'),
    'detector ONNX filename',
  );
  check(
    Array.isArray(detector.classes) &&
      detector.classes.length > 0 &&
      detector.classes.every((name) => typeof name === 'string' && name.trim()),
    'detector classes',
  );
  imageInput(detector.input, 'letterbox');
  const output = record(detector.output, 'detector output');
  check(
    shape(output.shape, 3) && output.shape[0] === 1 && output.dtype === 'float32',
    'detector output tensor',
  );
  check(
    typeof output.coordinates === 'string' &&
      /^normalized 0\.\.1 relative to the (?:\d+x\d+ )?letterboxed input$/.test(output.coordinates),
    'detector output coordinates',
  );
  if (output.format === 'yolov8') {
    check(output.shape[1] === 4 + detector.classes.length, 'YOLOv8 output channels');
    const rows =
      detector.classes.length === 1
        ? ['cx', 'cy', 'w', 'h', 'score']
        : ['cx', 'cy', 'w', 'h', ...detector.classes];
    check(matchesStrings(output.rows, rows), 'YOLOv8 output rows');
  } else {
    check(
      output.format === 'yolov10' &&
        output.shape[2] === 6 &&
        matchesStrings(output.rows, ['x1', 'y1', 'x2', 'y2', 'score', 'class']),
      'YOLOv10 output layout',
    );
  }
  check(probability(detector.score_threshold), 'detector score threshold');
  check(probability(detector.nms_iou_threshold), 'NMS IoU threshold');

  const classifier = record(root.classifier, 'classifier');
  check(
    asset(classifier.file, '.tflite') &&
      asset(classifier.file_int8, '.tflite') &&
      classifier.file !== classifier.file_int8,
    'classifier filenames',
  );
  check(
    classifier.file_onnx === undefined || asset(classifier.file_onnx, '.onnx'),
    'classifier ONNX filename',
  );
  check(
    classifier.file_int8_onnx === undefined || asset(classifier.file_int8_onnx, '.onnx'),
    'INT8 ONNX filename',
  );
  check(asset(classifier.labels_file, '.txt'), 'labels filename');
  imageInput(classifier.input, 'stretch');
  const probabilities = record(classifier.output, 'classifier output');
  check(
    shape(probabilities.shape, 2) &&
      probabilities.shape[0] === 1 &&
      probabilities.dtype === 'float32' &&
      probabilities.activation === 'softmax',
    'classifier output tensor',
  );
  check(
    labels.length === probabilities.shape[1] &&
      new Set(labels).size === labels.length &&
      labels.every((label) => label.trim().length > 0),
    'classifier label count or duplicate labels',
  );
  const int8 = record(classifier.int8, 'INT8 classifier');
  quantization(int8.input, 'INT8 input');
  quantization(int8.output, 'INT8 output');
  check(probability(classifier.score_threshold), 'classifier score threshold');
  check(integer(classifier.top_k, 1, labels.length), 'classifier top-k');
  check(integer(classifier.max_crops, 1, Number.MAX_SAFE_INTEGER), 'classifier max crops');

  return root as unknown as ModelContract;
}

export interface ModelTensors {
  inputs: readonly { shape: TensorShape; dataType: string }[];
  outputs: readonly { shape: TensorShape; dataType: string }[];
}

export function validateModel(
  model: ModelTensors,
  name: string,
  input: { shape: TensorShape; dtype: string },
  output: { shape: TensorShape; dtype: string },
): void {
  for (const [kind, tensors, expected] of [
    ['input', model.inputs, input],
    ['output', model.outputs, output],
  ] as const) {
    const tensor = tensors[0];
    if (
      tensors.length !== 1 ||
      tensor.dataType !== expected.dtype ||
      tensor.shape.length !== expected.shape.length ||
      expected.shape.some((dimension, index) => dimension !== tensor.shape[index])
    ) {
      throw new Error(
        `${name} ${kind}: expected ${expected.dtype} [${expected.shape}], found ` +
          tensors.map(({ dataType, shape }) => `${dataType} [${shape}]`).join(', '),
      );
    }
  }
}

export function onnxFiles(contract: ModelContract) {
  const { file_onnx: detector } = contract.detector;
  const { file_onnx: float, file_int8_onnx: int8 } = contract.classifier;
  return detector && float && int8 ? { detector, float, int8 } : null;
}
