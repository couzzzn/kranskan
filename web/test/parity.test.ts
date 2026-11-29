import path from 'node:path';
import { test } from 'vitest';
import { pipelineDefaults, runPipeline } from '../src/ml/pipeline';
import { contract, expectParity, labels, models, python, sampleFrame } from './parity-fixture';

test.each(['float', 'int8'] as const)(
  'real TFLite sample parity with the %s classifier',
  async (variant) => {
    const frame = sampleFrame();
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
    const result = await runPipeline(
      frame,
      contract,
      labels,
      { ...pipelineDefaults(contract), variant },
      detect,
      classifier,
      null,
      Date.now,
    );
    expectParity(result, variant === 'int8' ? 0.05 : 0.02);
  },
  20_000,
);
