# Kranskan mobile

Kranskan recognizes road signs from the camera on Android and iOS. The detector, both classifiers, and the label list ship with the app. Camera pixels are processed in memory on the device. The current model labels are placeholders for the future Polish sign dataset. The interface uses Polish or English according to the device language, with an override in Settings.

## Install and run

Use Node.js 20.19 or newer. Install Android Studio, JDK 17, and the Android SDK for API 35 on Windows, macOS, or Linux. The Expo SDK 53 Android build also needs its Gradle-selected NDK and CMake. SDK Manager or Gradle can install these once the SDK licenses are accepted. On macOS, install Xcode and CocoaPods for iOS development.

Run these commands from the repository root in PowerShell.

```powershell
cd mobile
npm ci
npm run android
```

Enable USB debugging and accept the connection prompt on a physical Android phone. Check that `adb devices -l` lists it before building. The Android script opens the device selector and starts Metro for the development client. If the development client cannot reach Metro over USB, run `adb reverse tcp:8081 tcp:8081`.

On a Mac with a connected iPhone, enable Developer Mode, trust the computer, and run `npm ci` followed by `npm run ios` from this directory. If Xcode asks for signing, select your development team for the generated Kranskan target. Expo prebuild generates both native projects. Run `npx expo start --dev-client` for subsequent JavaScript changes. Use a physical phone for camera, delegate, thermal, and throughput testing.

To test the embedded JavaScript bundle without Metro, use `npm run android -- --variant release` on Android, or `npm run ios -- --configuration Release` on a Mac. The Android development manifest allows Metro access. The Android release manifest removes internet access. Metro bundles all five model assets. Native resources also make them available in development builds without fetching them from Metro. A release package can therefore contain both copies. Model initialization reads the native copy and checks that its contract agrees with the JavaScript bundle. Benchmark sharing writes a local file and opens the system share sheet on request.

## Versions and architecture

| Component                    | Selected version                                              |
| ---------------------------- | ------------------------------------------------------------- |
| Expo development build       | SDK 53.0.20, legacy architecture                              |
| React Native / React         | 0.79.5 / 19.0.0                                               |
| VisionCamera / Worklets Core | 4.7.3 / 1.6.3                                                 |
| fast-tflite / resize plugin  | 1.6.1 / 3.2.0                                                 |
| Skia / Reanimated            | 2.0.0-next.4 / 3.17.x                                         |
| Navigation / State           | React Navigation 7 / Zustand 5                                |
| Language / Quality checks    | TypeScript 5.8 strict / Jest 29 + ts-jest / ESLint + Prettier |

Expo SDK 53 supplies the RN 0.79 and Skia 2 prerelease combination. VisionCamera 4 uses Worklets Core for frames, Skia uses the UI runtime from Reanimated, and Babel compiles each for its own runtime. The two Babel proposal plugins are explicitly installed because the selected Worklets Core compiler resolves them by name. The npm lockfile fixes indirect dependency versions. The postinstall script applies the checked-in fast-tflite patch before syncing the models. [Expo SDK 53 upgrade reference](https://docs.expo.dev/bare/upgrade/?fromSdk=52&toSdk=53)

VisionCamera keeps the native preview active while a single asynchronous frame worklet performs inference. It drops frames while busy and applies the Settings FPS limit. The resize plugin converts YUV and rotates/unmirrors the camera buffer. Shared TypeScript code applies the detector’s linear letterbox, inverse letterbox mapping, and the classifier’s area resize on original-resolution crops. The overlay applies preview scaling, center crop and front-camera mirroring to the resulting boxes. Only signs, dimensions and timing metadata cross to JavaScript. Skia draws from the UI-thread shared value.

Tracks use IoU association, need two observations to appear, and reuse classification on closely matching boxes for up to 350 ms. Recent classifications vote on the label. Tap a recent sign to see the configured top-k predictions. History de-duplicates a class for five seconds. Settings, history and the latest benchmark report are session-scoped.

The GPU setting tries Core ML on iOS and GPU followed by NNAPI on Android. If an accelerated model fails to load or invoke, the app tries the next delegate and can fall back to CPU. The debug overlay and benchmark show which interpreter delegate ran, including fallback. Partial delegation is possible. The fast-tflite patch keeps Android GPU creation, invocation, and cleanup on one native thread, uses the documented Core ML defaults, and selects two interpreter threads for CPU runs. [GPU delegate thread requirements](https://github.com/tensorflow/tensorflow/blob/master/tensorflow/lite/g3doc/android/delegates/gpu.md) · [Core ML delegate defaults](https://github.com/tensorflow/tensorflow/blob/master/tensorflow/lite/g3doc/performance/coreml_delegate.md)

## Update models

1. Update the TFLite files and `labels.txt` in [`ml/models/`](../ml/models/). Update the input/output shapes, dtypes, and INT8 tensor scales and zero points in [`model_contract.json`](../ml/models/model_contract.json). Increment its version.
2. Regenerate the parity fixture as described in the [repository README](../README.md), then run `npm run sync-models`. Commit the updated `model-assets.lock.json` with the model changes. The sync script rejects changed assets with the same or an older version and generates the mobile asset copies and filename map.
3. Rebuild the app. If iOS filenames changed, regenerate its native project using `npx expo prebuild --clean --platform ios` before building. Settings displays the contract version. Startup validates the shapes and dtypes for all three model files and verifies that the number of labels matches the classifier.

Contract v2 adds output dtypes and affine INT8 quantization measured directly from the bundled models. The classifier defaults keep Python’s argmax and unfiltered class scores. The live crop cap of three comes from the frontend integration notes. The app derives class count, input sizes, order of color channels, and thresholds from the contract. YOLOv8 uses strict score filtering and suppresses IoU equal to the NMS threshold. Equal scores use descending candidate index as a deterministic tie-break. NumPy’s default sort can reorder larger groups of ties differently.

## Run verification

Jest runs the TypeScript preprocessing, postprocessing, and classification logic with the real models for both classifier variants. A Python LiteRT subprocess decodes the PNG and invokes the models with raw tensors. All resize, crop, quantization, decode, NMS, and label-mapping decisions live in TypeScript. The sample test checks label order and class IDs exactly, normalized box coordinates within 0.01, and scores within 0.02. The tolerances cover interpolation rounding and delegate differences. The reference Python suite can be run independently.

Run these commands from the repository root in PowerShell.

```powershell
py -3.12 -m venv ml\.venv
ml\.venv\Scripts\python -m pip install -r ml\requirements.txt
cd mobile
npm ci
npm run typecheck
npm run lint
npm test
```

Jest detects the repository’s `ml/.venv` on Windows and Unix. Set `KRANSKAN_PYTHON` to a different interpreter path if needed. On Unix, use `python3 -m venv ml/.venv` and `ml/.venv/bin/python -m pip install -r ml/requirements.txt`.

## Physical-device checks and benchmark

1. Install a release build on an Android phone and an iPhone. Enable airplane mode before launch. Verify that denying camera access shows the system-settings link, then allow access and return to the app.
2. Display [the sample PNG](../ml/samples/synthetic_scene.png) on another screen. Check that both signs are named and that boxes stay aligned after turning the phone through both landscape orientations and switching front/back cameras. A separate live camera capture introduces exposure, color and framing effects, so use the Jest test for numeric parity.
3. Toggle torch and pause, resume, and background the app. Verify that the camera indicator turns off when paused or backgrounded and that scanning resumes correctly. Switch Float32 and INT8, try CPU and GPU, and confirm the debug overlay reports the actual delegate.
4. Start a 60-second benchmark on a mid-range phone. Scan at least two visible signs and let the run finish. Repeat with CPU, GPU and INT8. Set the inference limit to 30 FPS when measuring whether the hardware can sustain at least 15 FPS. Open the report and export both JSON and CSV. Verify that the summary, stage percentiles, per-frame detections, and telemetry rows are present.

End-to-end FPS counts completed inferences over the timed window. Timing begins after the first completed frame. The latency breakdown uses nearest-rank p50/p95. The classifier stage includes crop extraction, resize, quantization, inference, and tracking. The resize stage includes camera conversion and detector letterboxing. A test run can be stopped early, and losing the foreground or pausing interrupts it.

Telemetry is sampled about once per second. Android reports process PSS, battery level and battery temperature if the device supplies it. Android 10 and later expose thermal status. iOS reports the process physical memory footprint, battery level when available, and thermal state. The iOS temperature field is unavailable because iOS exposes thermal state as its public temperature-related metric. Battery percentage is a coarse reading over a short run. Camera frames and sign labels are excluded from exported benchmark data.

Physical-device throughput and latency remain unmeasured. If a mid-range phone falls short, compare the stage p95 values. Detector-bound runs can benefit from acceleration or a smaller detector export with a bumped contract. For crop-bound runs, use INT8 or lower the crop cap. If conversion dominates, test a lower camera resolution. Frame skipping keeps the preview responsive when inference takes longer than the requested frame interval.
