# Web scanner integration

Kranskan is a React PWA served by GitHub Pages under `/kranskan/`. The browser downloads static assets from the same origin and processes camera frames locally. The service worker precaches the app shell, the ONNX Runtime WASM files, the sample image, and all model assets. Wait for **Ready offline** before testing in airplane mode.

## Model assets

The contract and label list live in `ml/models/`. The web build copies them and the ONNX files to `web/public/models/`. The versioned lock checks the contract, labels, ONNX files, and TFLite references used by the Python tests. Increment `version` whenever the model assets change, run `npm run sync-models` in `web/`, and commit the updated lock. Recognition remains gated until all three ONNX filenames are present. [Model contract](../ml/models/model_contract.json) · [Asset sync script](../web/scripts/sync-models.mjs)

| Contract key | Model |
| --- | --- |
| `detector.file_onnx` | YOLO road-sign detector |
| `classifier.file_onnx` | Float32 sign classifier |
| `classifier.file_int8_onnx` | INT8 sign classifier |

The browser validates input and output shapes and dtypes against the contract. It uses WebGPU with WASM fallback by default. Settings can select WASM explicitly. GitHub Pages runs WASM with one thread because it lacks cross-origin isolation headers. The benchmark reports the session provider, which may delegate individual operations to the CPU. [Session loader](../web/src/ml/models.ts)

## Camera and recognition

1. The `playsinline` video delivers upright frames. The frame loop respects the configured FPS cap and skips a frame while inference is in progress.
2. A hidden canvas reads RGBA pixels at the source resolution, and the app packs RGB pixels for the shared TypeScript pipeline.
3. The pipeline letterboxes the detector input, applies the contract thresholds and NMS, and maps the boxes back to the original frame. The classifier crops the original frame, applies the contract’s channel order (RGB since contract v4; earlier models used BGR), and uses the configured Float32 or INT8 path.
4. The tracker requires two live observations, votes across recent classifications, and reuses classifications for overlapping tracks. History and local-voice announcements de-duplicate labels within five seconds.
5. The Canvas 2D overlay matches the video’s `object-fit: cover` crop and front-camera mirroring. Recognition pauses when the page is hidden. Wake Lock keeps the screen awake during scanning when supported. [Shared pipeline](../web/src/ml/pipeline.ts) · [Frame loop](../web/src/camera/useWebRecognition.ts) · [Overlay](../web/src/ui/SignOverlay.tsx)

## Verify a build

- Run `npm run typecheck`, `npm run lint`, and `npm test` in `web/`. Parity tests use the actual TFLite models through Python LiteRT and the ONNX models through `onnxruntime-node`. Both classifier variants must match the sample’s label order and class IDs exactly, normalized boxes within ±0.01, and scores within ±0.02. [Sample image](../ml/samples/synthetic_scene.png) · [Expected results](../ml/samples/synthetic_scene.expected.json)
- Test the production build in iOS Safari and Android Chrome. Install it, wait for **Ready offline**, enable airplane mode, and launch it from the home screen. Point the camera at the sample on another display in both orientations. Check that the boxes follow **B-20 Stop** and **B-2 Zakaz wjazdu**.
- Run the benchmark on each phone and export JSON or CSV. Record the device, browser, selected provider, and end-to-end FPS with the change. Use the p50/p95 stages to compare processing costs. Device telemetry includes only browser-exposed values. Battery temperature and thermal state are unavailable. The memory value reports the browser’s JavaScript heap when available.
- Check that the network panel shows only static same-origin requests. Use the browser’s camera permission UI if access is denied. On iOS, check **Settings → Safari → Camera** or Safari’s site settings.
