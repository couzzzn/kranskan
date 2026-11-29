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

Datasets are not stored in the repo (`ml/data/` is git-ignored).

### Classifier (Polish sign codes)

The classifier is trained on public European datasets mapped to Polish codes (`training/class_map.csv`):
[GTSRB](https://benchmark.ini.rub.de/gtsrb_dataset.html) (Germany) and
[BelgiumTSC](https://btsd.ethz.ch/shareddata/) (Belgium). Download and extract them into `ml/data/raw/`
(`GTSRB/Final_Training`, `GTSRB/Final_Test`, `GT-final_test.csv`, `Training/`, `Testing/`).

```powershell
cd ml
py -3.12 -m venv .venv-train
.venv-train\Scripts\python -m pip install tensorflow-cpu albumentations pandas scikit-learn matplotlib ai-edge-litert opencv-python

.venv-train\Scripts\python training\prepare_classifier_data.py     # -> data/classification/{train,val,test}.npz
.venv-train\Scripts\python training\train_classifier.py            # -> training/runs/classifier-<time>/
.venv-train\Scripts\python training\evaluate_classifier.py training\runs\classifier-<time>
.venv-train\Scripts\python training\install_classifier.py training\runs\classifier-<time>
```

Training augments every sample: brightness/contrast/gamma (incl. dark), blur, low resolution, noise,
JPEG artifacts, shadows, partial occlusion, small rotations/perspective, and turns white warning signs
yellow (Polish A-series). It never flips images, except to create the mirrored partner of left/right
pairs (e.g. A-3 from A-4). Classes with fewer than 25 training images are dropped automatically.
To add classes, extend `classes.csv` / `class_map.csv` (or add a new dataset to `prepare_classifier_data.py`).

### Detector

Notebooks in `ml/training/` are meant for a GPU machine (e.g. Colab). Install `requirements-train.txt`.
Detection data (YOLO format, Roboflow): set `ROBOFLOW_API_KEY`, `ROBOFLOW_WORKSPACE`, `ROBOFLOW_PROJECT`,
`ROBOFLOW_VERSION` environment variables. Never commit API keys.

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
- [x] Classifier v2: 59 Polish sign classes from GTSRB + BelgiumTSC, MobileNetV3-Small, RGB 64×64.
      Test accuracy 96.6% float / 91.8% INT8 (14k held-out images). Prefer the float model.
- [ ] Add real Polish photos (yellow A-series, D-40/D-41, A-9, B-9, D-2) and an `unknown` class.
- [ ] Retrain detector (YOLOv10 per project doc); export TFLite.
- [x] Browser scanner, settings, history, and benchmark reporting.
- [ ] Record benchmarks on a physical iPhone and Android device.
