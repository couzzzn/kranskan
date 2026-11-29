import path from 'node:path';
import { InferenceSession, Tensor } from 'onnxruntime-node';
import { test } from 'vitest';
import { onnxFiles } from '../src/ml/contract';
import { pipelineDefaults, runPipeline, type ClassifierInference } from '../src/ml/pipeline';
import { contract, expectParity, labels, models, sampleFrame } from './parity-fixture';

const files = onnxFiles(contract);
const name = files
  ? 'ONNX parity (%s)'
  : 'ONNX parity (%s) pending ONNX files in the model contract';

test.skipIf(!files).each(['float', 'int8'] as const)(
  name,
  async (variant) => {
    if (!files) return;
    const detector = await InferenceSession.create(path.join(models, files.detector));
    try {
      const classifier = await InferenceSession.create(path.join(models, files[variant]));
      try {
        const { detector: detectorSpec, classifier: classifierSpec } = contract;
        async function detect(input: Float32Array) {
          const output = await detector.run({
            [detector.inputNames[0]]: new Tensor('float32', input, detectorSpec.input.shape),
          });
          const values = output[detector.outputNames[0]].data;
          if (!(values instanceof Float32Array))
            throw new Error('Expected Float32 detector output.');
          return values;
        }
        const model: ClassifierInference =
          variant === 'int8'
            ? {
                variant,
                async run(input) {
                  const output = await classifier.run({
                    [classifier.inputNames[0]]: new Tensor(
                      'int8',
                      input,
                      classifierSpec.input.shape,
                    ),
                  });
                  const values = output[classifier.outputNames[0]].data;
                  if (!(values instanceof Int8Array))
                    throw new Error('Expected INT8 classifier output.');
                  return values;
                },
              }
            : {
                variant,
                async run(input) {
                  const output = await classifier.run({
                    [classifier.inputNames[0]]: new Tensor(
                      'float32',
                      input,
                      classifierSpec.input.shape,
                    ),
                  });
                  const values = output[classifier.outputNames[0]].data;
                  if (!(values instanceof Float32Array))
                    throw new Error('Expected Float32 classifier output.');
                  return values;
                },
              };
        const buffers = {
          detector: new Float32Array(detectorSpec.input.shape[1] ** 2 * 3),
          crop: new Float32Array(classifierSpec.input.shape[1] * classifierSpec.input.shape[2] * 3),
          quantized: new Int8Array(
            classifierSpec.input.shape[1] * classifierSpec.input.shape[2] * 3,
          ),
        };
        for (let frame = 0; frame < 2; frame++)
          expectParity(
            await runPipeline(
              sampleFrame(),
              contract,
              labels,
              { ...pipelineDefaults(contract), variant },
              detect,
              model,
              null,
              Date.now,
              undefined,
              buffers,
            ),
            variant === 'int8' ? 0.05 : 0.02,
          );
      } finally {
        await classifier.release();
      }
    } finally {
      await detector.release();
    }
  },
  30_000,
);
