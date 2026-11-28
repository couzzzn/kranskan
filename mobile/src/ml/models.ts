import { Asset } from 'expo-asset';
import { Platform } from 'react-native';
import {
  loadTensorflowModel,
  type TensorflowModel,
  type TensorflowModelDelegate,
} from 'react-native-fast-tflite';
import { deviceModule } from '../native';
import { validateContract, validateModel, type ModelContract } from './contract';
import { modelAssets, packagedContract } from './generatedModels';
import { parseLabels } from './labels';
import type { ModelVariant } from './pipeline';

export interface ModelBundle {
  contract: ModelContract;
  labels: readonly string[];
  uris: { detector: string; float: string; int8: string };
}

export interface LoadedModels {
  detector: TensorflowModel;
  classifier: TensorflowModel;
  delegate: TensorflowModelDelegate;
}

export type DelegatePreference = 'gpu' | 'cpu';

export function delegateOrder(preference: DelegatePreference): TensorflowModelDelegate[] {
  if (preference === 'cpu') return ['default'];
  return Platform.OS === 'android' ? ['android-gpu', 'nnapi', 'default'] : ['core-ml', 'default'];
}

function assetFilename(moduleId: number): string {
  const { name, type } = Asset.fromModule(moduleId);
  return `${name}.${type}`;
}

export async function openModelBundle(): Promise<ModelBundle> {
  const files = {
    labels: assetFilename(modelAssets.labels),
    detector: assetFilename(modelAssets.detector),
    float: assetFilename(modelAssets.float),
    int8: assetFilename(modelAssets.int8),
  };
  const [contractText, labelsText] = await Promise.all([
    deviceModule.readAsset('model_contract.json'),
    deviceModule.readAsset(files.labels),
  ]);
  const nativeContract: unknown = JSON.parse(contractText);
  if (JSON.stringify(nativeContract) !== JSON.stringify(packagedContract)) {
    throw new Error(
      'The JavaScript and native model contracts differ. Rebuild after syncing models.',
    );
  }
  const labels = parseLabels(labelsText);
  const contract = validateContract(nativeContract, labels);
  if (
    contract.detector.file !== files.detector ||
    contract.classifier.file !== files.float ||
    contract.classifier.file_int8 !== files.int8 ||
    contract.classifier.labels_file !== files.labels
  ) {
    throw new Error(
      'The bundled model filenames and contract differ. Rebuild after syncing models.',
    );
  }
  const [detector, float, int8] = await Promise.all(
    [files.detector, files.float, files.int8].map((name) =>
      deviceModule.modelUri(name, contract.version),
    ),
  );
  if (![detector, float, int8].every((uri) => uri.startsWith('file://'))) {
    throw new Error('A bundled model could not be resolved to a local file.');
  }
  const bundle = { contract, labels, uris: { detector, float, int8 } };
  // Check all three artifacts at startup, including the initially inactive classifier.
  await loadModels(bundle, 'float', 'default');
  const other = await loadTensorflowModel({ url: int8 });
  validateModel(
    other,
    contract.classifier.file_int8,
    { shape: contract.classifier.input.shape, dtype: contract.classifier.int8.input.dtype },
    { shape: contract.classifier.output.shape, dtype: contract.classifier.int8.output.dtype },
  );
  return bundle;
}

export async function loadModels(
  bundle: ModelBundle,
  variant: ModelVariant,
  delegate: TensorflowModelDelegate,
): Promise<LoadedModels> {
  const detector = await loadTensorflowModel({ url: bundle.uris.detector }, delegate);
  const config = bundle.contract;
  validateModel(detector, config.detector.file, config.detector.input, config.detector.output);
  const classifier = await loadTensorflowModel({ url: bundle.uris[variant] }, delegate);
  const spec = config.classifier;
  const dtype = variant === 'int8' ? spec.int8 : { input: spec.input, output: spec.output };
  validateModel(
    classifier,
    variant === 'int8' ? spec.file_int8 : spec.file,
    { shape: spec.input.shape, dtype: dtype.input.dtype },
    { shape: spec.output.shape, dtype: dtype.output.dtype },
  );
  return { detector, classifier, delegate };
}
