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
│   │   ├── classifier_cnn.ipynb     #   CNN + Bayesian hyperparameter search
│   │   ├── prune_detector.py
│   │   ├── export_onnx.py           #   TFLite -> ONNX (run in the export env)
│   │   ├── hyperparams_bo_results.csv
│   │   └── calibration_20x128x128x3_float32.npy
│   ├── samples/                     # Parity sample for the frontend (image + expected output)
│   ├── tests/                       # pytest suite (synthetic images, no dataset needed)
│   ├── requirements.txt             # Runtime + tests
│   ├── requirements-train.txt       # Training extras
│   └── requirements-export.txt      # ONNX export (Python 3.11, separate env)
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

Notebooks in `ml/training/` are meant for a GPU machine (e.g. Colab). Install `requirements-train.txt`.
Datasets are not stored in the repo:

- Detection (YOLO format, Roboflow): set `ROBOFLOW_API_KEY`, `ROBOFLOW_WORKSPACE`, `ROBOFLOW_PROJECT`,
  `ROBOFLOW_VERSION` environment variables. Never commit API keys.
- Classification: `ml/data/classification/` with `Train/<class_id>/*.png`, `Test/*.png`,
  `labels.csv` (`ClassId,Name`) and `test_labels.csv` (`ClassId,Path`).

After exporting new models, copy them into `ml/models/` and convert them to ONNX:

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
- [ ] Collect/label a Polish road sign dataset (current 15 classes are placeholders).
- [ ] Retrain detector (YOLOv10 per project doc) and classifier; export TFLite.
- [x] Browser scanner, settings, history, and benchmark reporting.
- [ ] Record benchmarks on a physical iPhone and Android device.
