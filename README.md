# Kranskan: real-time road sign recognition

Installable web app for recognizing road signs directly on an iPhone or Android device. The browser runs the YOLO detector and CNN classifier with ONNX Runtime. GitHub Pages serves the app and model files.

[Open Kranskan on GitHub Pages](https://couzzzn.github.io/kranskan/)

## Web app

On iOS, open Kranskan in Safari and choose **Share → Add to Home Screen**. On Android, open it in Chrome and choose **Install app** from the menu. Wait for **Ready offline** before going into airplane mode. Allow camera access when starting the scanner.

For local development, run these commands from the repository root.

```sh
cd web
npm ci
npm run dev
```

Vite serves the app at `/kranskan/`. Use `npm run build` and `npm run preview` to test the production service worker. Run `npm run typecheck`, `npm run lint` and `npm test` from `web/`. The parity suites use the Python environment in `ml/.venv` or the interpreter specified by `KRANSKAN_PYTHON`. Set up the environment with `python3 -m venv ml/.venv` and `ml/.venv/bin/python -m pip install -r ml/requirements.txt` on Unix, or use the PowerShell steps below.

For GitHub Pages, set **Settings → Pages → Source** to **GitHub Actions** in this public repository. The workflow builds and deploys `web/dist` on pushes to `master`. The scanner uses HTTPS for camera access and service worker registration. [Deployment workflow](.github/workflows/deploy-pages.yml)

## Project structure

```
kranskan/
├── ml/                              # Backend: models, training, reference pipeline
│   ├── models/                      # Deployable artifacts (used by the app)
│   │   ├── sign_detector.tflite
│   │   ├── sign_classifier.tflite
│   │   ├── sign_classifier_int8.tflite
│   │   ├── *.onnx                   # Same three models for the web app (onnxruntime-web)
│   │   ├── labels.txt
│   │   └── model_contract.json      # Input/output spec shared with the frontend
│   ├── signrec/                     # Python reference implementation of the pipeline
│   │   ├── detector.py              #   letterbox, YOLO decode, NMS
│   │   ├── classifier.py            #   crop classification (float + INT8)
│   │   ├── pipeline.py              #   detector -> crops -> classifier
│   │   └── __main__.py              #   CLI: image or webcam
│   ├── training/                    # Notebooks + scripts to (re)train and export models
│   │   ├── detector_yolov8.ipynb    #   current deployed detector
│   │   ├── detector_yolov10.ipynb   #   YOLOv10 variant (target per project doc)
│   │   ├── classes.csv              #   Polish sign codes + names (+ left/right mirror pairs)
│   │   ├── class_map.csv            #   GTSRB / BelgiumTSC class -> Polish code
│   │   ├── prepare_classifier_data.py
│   │   ├── train_classifier.py      #   MobileNetV3-Small + augmentation -> TFLite float/INT8
│   │   ├── evaluate_classifier.py   #   test-set accuracy, per-class metrics, confusions
│   │   ├── corruptions.py           #   fixed blur/weather/warp corruptions for robustness evaluation
│   │   ├── robust_finetune_kaggle.ipynb  # Kaggle GPU: robustness fine-tune of detector + classifier
│   │   ├── install_classifier.py    #   copy a run into models/ + update the contract
│   │   ├── classifier_cnn.ipynb     #   original CNN notebook (superseded)
│   │   ├── prune_detector.py
│   │   ├── export_onnx.py           #   TFLite -> ONNX (run in the export env)
│   │   ├── hyperparams_bo_results.csv
│   │   └── calibration_20x128x128x3_float32.npy
│   ├── samples/                     # Parity sample for the frontend (image + expected output)
│   ├── tests/                       # pytest suite (synthetic images, no dataset needed)
│   ├── requirements.txt             # Runtime + tests
│   ├── requirements-train.txt       # Training extras
│   ├── requirements-export.txt      # ONNX export (Python 3.11, separate env)
│   └── data/                        # Datasets (git-ignored)
├── docs/
│   └── frontend-notes.md            # How to integrate the models in the app
└── web/                             # React PWA, tests and static build
```

## Backend quick start (Windows, Python 3.12)

```powershell
cd ml
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt

.venv\Scripts\python -m pytest                                   # run tests
.venv\Scripts\python -m signrec samples\synthetic_scene.png      # JSON result
.venv\Scripts\python -m signrec photo.jpg --save annotated.jpg   # annotated image
.venv\Scripts\python -m signrec --webcam                         # live demo (q to quit)
```

## Training

Datasets are not stored in the repo (`ml/data/` is git-ignored). Both models are trained on:

- [European Traffic Sign Collection](https://huggingface.co/datasets/dsilbermann/european_traffic_signs)
  (22k street scenes, 39k signs; Poland, Slovenia, Croatia, Belgium, Germany, Russia; CC BY-NC-SA 4.0,
  Polish part Apache 2.0). Download into `ml/data/raw/etsc/`:
  `.venv-train\Scripts\python -c "from huggingface_hub import snapshot_download; snapshot_download('dsilbermann/european_traffic_signs', repo_type='dataset', local_dir='data/raw/etsc')"`
- [GTSRB](https://benchmark.ini.rub.de/gtsrb_dataset.html) (classifier only), extracted into `ml/data/raw/`
  (`GTSRB/Final_Training`, `GTSRB/Final_Test`, `GT-final_test.csv`).

```powershell
cd ml
py -3.12 -m venv .venv-train
.venv-train\Scripts\python -m pip install tensorflow-cpu albumentations pandas scikit-learn matplotlib ai-edge-litert opencv-python huggingface_hub
.venv-train\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv-train\Scripts\python -m pip install ultralytics
```

### Classifier (Polish sign codes)

Source classes are mapped to Polish codes in `training/class_map.csv`. Supplementary plates/panels and
random background patches form an `Unknown` class, so false detections are rejected instead of mislabelled.

```powershell
.venv-train\Scripts\python training\prepare_classifier_data.py     # -> data/classification/{train,val,test}.npz
.venv-train\Scripts\python training\train_classifier.py            # -> training/runs/classifier-<time>/
.venv-train\Scripts\python training\evaluate_classifier.py training\runs\classifier-<time>
.venv-train\Scripts\python training\install_classifier.py training\runs\classifier-<time>
```

Training augments every sample: brightness/contrast/gamma (incl. dark), blur, fog/rain/snow, low resolution,
noise, JPEG artifacts, shadows, partial occlusion, small rotations/perspective, bent-plate distortions, and turns white warning signs
from non-Polish sources yellow (Polish A-series). It never flips images, except to create the mirrored
partner of left/right pairs (e.g. A-3 from A-4). Classes with fewer than 25 training images are dropped.
To add classes, extend `classes.csv` / `class_map.csv` (or add a new dataset to `prepare_classifier_data.py`).

### Detector (single class "sign", YOLOv8n)

```powershell
.venv-train\Scripts\python training\prepare_detector_data.py       # -> data/detection/ (YOLO format)
.venv-train\Scripts\python training\train_detector.py              # CPU is slow; --device 0 on a GPU/Colab
```

The output format stays YOLOv8 `[1, 5, 8400]`, so the contract and the app don't change. Ultralytics can't
export TFLite on Windows, so `train_detector.py` exports ONNX, scales boxes to 0..1 and converts with
onnx2tf from `.venv-export`. Copy `training/runs/sign_detector*/weights/sign_detector.tflite` to `models/`.
Compare detectors on the held-out test scenes (recall/precision per country and sign size):
`.venv\Scripts\python training\evaluate_detector.py models\sign_detector.tflite <new>.tflite`.

### Robustness (blur, weather, dusk, tilted / bent signs)

`training/robust_finetune_kaggle.ipynb` fine-tunes the current detector (`models/sign_detector.pt`,
`train_detector.py --weights models/sign_detector.pt --robust`) and retrains the classifier on a Kaggle GPU.
Measure before/after with fixed, reproducible corruptions (`training/corruptions.py`):

```powershell
.venv\Scripts\python training\evaluate_detector.py models\sign_detector.tflite <new>.tflite --corrupt --limit 800
.venv-train\Scripts\python training\evaluate_classifier.py models --corrupt
```
The older Roboflow notebooks (`detector_yolov8.ipynb`, `detector_yolov10.ipynb`) need
`ROBOFLOW_API_KEY`, `ROBOFLOW_WORKSPACE`, `ROBOFLOW_PROJECT`, `ROBOFLOW_VERSION`. Never commit API keys.

### After any model change

```powershell
cd ml
py -3.11 -m venv .venv-export
.venv-export\Scripts\python -m pip install -r requirements-export.txt
.venv-export\Scripts\python training\export_onnx.py
```

Then update `labels.txt` and `model_contract.json`
(bump `version`), regenerate `samples/synthetic_scene.expected.json`, and run the tests
(they also check that the ONNX models match the TFLite ones).

## Status / next steps

- [x] Reference pipeline + tests working with the bundled models.
- [x] Classifier v3: 88 Polish sign classes + `Unknown`, trained on European street scenes (incl. Poland)
      + GTSRB, MobileNetV3-Small RGB 80×80. Test accuracy 97.0% float / 88.6% INT8; Polish street photos
      87.4% (v2: 57.5%). Prefer the float model.
- [x] Detector v2: YOLOv8n trained on European street scenes (Kaggle/Colab GPU). Test recall 87% / precision
      83% (old: 69% / 67%); Polish photos recall 60% (old 31%); signs >96 px 98%. Kept float32: full INT8
      dropped recall to 39%, and in onnxruntime-web float32 is already faster than the old INT8 detector.
- [x] Detector v3: v2 fine-tuned for blur/weather/dusk/tilt (`--robust`), score threshold 0.2. Clean test
      unchanged (recall 88%, small signs 56%, precision 79%); recall under motion blur 83→88%, fog 70→80%,
      rain 81→88% (at the old 0.25 threshold).
- [x] Classifier v4: retrained with weather/blur/bent-plate augmentations. Clean test 96.7% float / 91.8% INT8
      (v3: 97.0% / 88.6%); under rain 73.9→82.8%, snow 90.7→94.1%, fog 91.7→93.6%.
- [ ] Synthetic training data from official Polish sign drawings + screen-capture augmentation.
- [ ] Retrain detector (YOLOv10 per project doc); export TFLite.
- [x] Browser scanner, settings, history, and benchmark reporting.
- [ ] Record benchmarks on a physical iPhone and Android device.
