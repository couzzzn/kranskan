import { createHash } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const web = fileURLToPath(new URL('..', import.meta.url));
const source = path.resolve(web, '../ml/models');
const target = path.join(web, 'public/models');
const contractName = 'model_contract.json';

function read(filename, folder) {
  if (typeof filename !== 'string' || !/^[\w.-]+$/.test(filename) || filename.startsWith('.')) {
    throw new Error(`Invalid asset filename: ${filename}`);
  }
  return fs.readFileSync(path.join(folder, filename));
}

function writeIfChanged(filename, data) {
  const bytes = Buffer.from(data);
  if (fs.existsSync(filename) && fs.readFileSync(filename).equals(bytes)) return;
  const temporary = path.join(
    path.dirname(filename),
    `.${path.basename(filename)}.${process.pid}.tmp`,
  );
  try {
    fs.writeFileSync(temporary, bytes);
    fs.renameSync(temporary, filename);
  } finally {
    fs.rmSync(temporary, { force: true });
  }
}

try {
  const contract = JSON.parse(read(contractName, source));
  if (!Number.isSafeInteger(contract.version) || contract.version < 1) {
    throw new Error('Contract version must be a positive integer.');
  }

  const files = {
    contract: contractName,
    labels: contract.classifier.labels_file,
    detector: contract.detector.file,
    float: contract.classifier.file,
    int8: contract.classifier.file_int8,
  };
  const onnx = [
    contract.detector.file_onnx,
    contract.classifier.file_onnx,
    contract.classifier.file_int8_onnx,
  ].filter((value) => value !== undefined);
  if (onnx.some((file) => typeof file !== 'string' || !/^[\w][\w.-]*\.onnx$/.test(file))) {
    throw new Error('Invalid ONNX model filename.');
  }

  // Keep validating the TFLite references for the Python parity suite.
  const filenames = [...Object.values(files), ...onnx];
  const contents = filenames.map((filename) => [filename, read(filename, source)]);
  const hash = createHash('sha256');
  for (const [filename, bytes] of contents) {
    // Keep the version check stable across LF and CRLF developer checkouts.
    const canonical =
      filename === contractName
        ? Buffer.from(JSON.stringify(contract))
        : filename.endsWith('.txt')
          ? Buffer.from(bytes.toString('utf8').replace(/\r\n/g, '\n'))
          : bytes;
    hash.update(JSON.stringify([filename, canonical.length])).update(canonical);
    if (filename.endsWith('.tflite') && bytes.toString('ascii', 4, 8) !== 'TFL3') {
      throw new Error(`${filename} is not a TFLite FlatBuffer.`);
    }
  }
  const digest = hash.digest('hex');
  const lockPath = path.join(web, 'model-assets.lock.json');
  const previous = fs.existsSync(lockPath) ? JSON.parse(fs.readFileSync(lockPath, 'utf8')) : null;
  if (
    previous &&
    (previous.version > contract.version ||
      (previous.version === contract.version && previous.sha256 !== digest))
  ) {
    throw new Error('Model assets changed without incrementing model_contract.json version.');
  }

  fs.mkdirSync(target, { recursive: true });
  const publicFiles = new Set([contractName, files.labels, ...onnx]);
  for (const entry of fs.readdirSync(target)) {
    if (!publicFiles.has(entry) && /^[\w][\w.-]*\.(onnx|txt|json)$/.test(entry)) {
      fs.rmSync(path.join(target, entry), { force: true });
    }
  }
  for (const [filename, bytes] of contents) {
    if (publicFiles.has(filename)) writeIfChanged(path.join(target, filename), bytes);
  }

  const ortDist = path.join(web, 'node_modules/onnxruntime-web/dist');
  const ort = path.join(web, 'public/ort');
  fs.mkdirSync(ort, { recursive: true });
  // The pinned WebGPU entry point uses the Asyncify runtime for both providers.
  for (const ext of ['wasm', 'mjs']) {
    const filename = `ort-wasm-simd-threaded.asyncify.${ext}`;
    writeIfChanged(path.join(ort, filename), read(filename, ortDist));
  }

  const samples = path.join(web, 'public/samples');
  fs.mkdirSync(samples, { recursive: true });
  writeIfChanged(
    path.join(samples, 'synthetic_scene.png'),
    read('synthetic_scene.png', path.join(source, '../samples')),
  );
  writeIfChanged(
    lockPath,
    JSON.stringify({ version: contract.version, sha256: digest }, null, 2) + '\n',
  );
  console.log(`Synced Kranskan model contract v${contract.version}.`);
  if (onnx.length < 3) console.log('ONNX recognition is gated pending all three ONNX model files.');
} catch (error) {
  console.error(`Model sync failed: ${error.message}`);
  process.exitCode = 1;
}
