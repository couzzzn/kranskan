import type { InferenceSession, Tensor } from 'onnxruntime-web';
import { onnxFiles, validateContract, validateModel, type ModelContract } from './contract';
import { parseLabels } from './labels';
import type { ClassifierInference, ModelVariant } from './pipeline';

export type Provider = 'webgpu' | 'wasm';

export interface ModelAssets {
  contract: ModelContract;
  labels: string[];
  files: ReturnType<typeof onnxFiles>;
}

export interface ModelSessions {
  provider: Provider;
  detect(input: Float32Array): Promise<Float32Array>;
  classifier: ClassifierInference;
  release(): Promise<void>;
}

export function assetUrl(path: string) {
  return `${import.meta.env.BASE_URL}${path}`;
}

async function fetchAsset(relative: string) {
  const response = await fetch(assetUrl(relative));
  if (!response.ok) throw new Error(`${relative} (${response.status})`);
  return response;
}

export async function loadModelAssets(): Promise<ModelAssets> {
  const raw: unknown = await (await fetchAsset('models/model_contract.json')).json();
  // The contract is validated against the actual labels after resolving their safe filename.
  if (
    typeof raw !== 'object' ||
    raw === null ||
    !('classifier' in raw) ||
    typeof raw.classifier !== 'object' ||
    raw.classifier === null ||
    !('labels_file' in raw.classifier) ||
    typeof raw.classifier.labels_file !== 'string' ||
    !/^[\w][\w.-]*\.txt$/.test(raw.classifier.labels_file)
  ) {
    throw new Error('Invalid classifier label asset.');
  }
  const labels = parseLabels(
    await (await fetchAsset(`models/${raw.classifier.labels_file}`)).text(),
  );
  const contract = validateContract(raw, labels);
  return { contract, labels, files: onnxFiles(contract) };
}

type Spec = { shape: readonly number[]; dtype: string };

function verify(session: InferenceSession, name: string, input: Spec, output: Spec) {
  const describe = (metadata: readonly InferenceSession.ValueMetadata[]) =>
    metadata.map((value) =>
      value.isTensor
        ? {
            shape: value.shape.map((dimension) => (typeof dimension === 'number' ? dimension : -1)),
            dataType: value.type,
          }
        : { shape: [], dataType: 'non-tensor' },
    );
  validateModel(
    { inputs: describe(session.inputMetadata), outputs: describe(session.outputMetadata) },
    name,
    input,
    output,
  );
}

function runner(session: InferenceSession, createTensor: typeof Tensor) {
  let previous: Float32Array | Int8Array | undefined;
  let tensor: Tensor;
  return async (input: Float32Array | Int8Array, shape: readonly number[]) => {
    if (input !== previous) {
      tensor?.dispose();
      previous = input;
      tensor =
        input instanceof Int8Array
          ? new createTensor('int8', input, shape)
          : new createTensor('float32', input, shape);
    }
    const result = await session.run({ [session.inputNames[0]]: tensor });
    return result[session.outputNames[0]].data;
  };
}

export async function loadModelSessions(
  assets: ModelAssets,
  variant: ModelVariant,
  preferred: Provider,
): Promise<ModelSessions> {
  if (!assets.files) throw new Error('The ONNX models are not listed in the contract.');
  const ort = await import('onnxruntime-web/webgpu');
  ort.env.wasm.wasmPaths = new URL(assetUrl('ort/'), globalThis.location.href).href;
  ort.env.wasm.numThreads = globalThis.crossOriginIsolated
    ? Math.min(4, navigator.hardwareConcurrency || 1)
    : 1;

  const { contract, files } = assets;
  const attempts: Provider[] =
    preferred === 'webgpu' && 'gpu' in navigator ? ['webgpu', 'wasm'] : ['wasm'];
  let failure: unknown;
  for (const provider of attempts) {
    const loaded: InferenceSession[] = [];
    try {
      const open = async (file: string, input: Spec, output: Spec) => {
        // Separate attempts ensure the UI records the session's selected provider.
        const session = await ort.InferenceSession.create(assetUrl(`models/${file}`), {
          executionProviders: [provider],
        });
        loaded.push(session);
        verify(session, file, input, output);
        return runner(session, ort.Tensor);
      };
      const detector = await open(
        files.detector,
        contract.detector.input,
        contract.detector.output,
      );
      const { input, output, int8 } = contract.classifier;
      const classifier = await open(
        files[variant],
        {
          shape: input.shape,
          dtype: variant === 'int8' ? int8.input.dtype : input.dtype,
        },
        {
          shape: output.shape,
          dtype: variant === 'int8' ? int8.output.dtype : output.dtype,
        },
      );
      const classifierRun: ClassifierInference =
        variant === 'int8'
          ? {
              variant,
              run: async (data) => {
                const values = await classifier(data, input.shape);
                if (!(values instanceof Int8Array))
                  throw new Error('Unexpected classifier output type.');
                return values;
              },
            }
          : {
              variant,
              run: async (data) => {
                const values = await classifier(data, input.shape);
                if (!(values instanceof Float32Array))
                  throw new Error('Unexpected classifier output type.');
                return values;
              },
            };
      return {
        provider,
        classifier: classifierRun,
        async detect(data) {
          const values = await detector(data, contract.detector.input.shape);
          if (!(values instanceof Float32Array))
            throw new Error('Unexpected detector output type.');
          return values;
        },
        async release() {
          await Promise.allSettled(loaded.map((session) => session.release()));
        },
      };
    } catch (error) {
      await Promise.allSettled(loaded.map((session) => session.release()));
      failure = error;
    }
  }
  throw failure;
}
