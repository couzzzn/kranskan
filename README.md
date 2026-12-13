# Kranskan: real-time road sign recognition

Installable web app for recognizing Polish road signs on an iPhone or Android device. The browser runs a YOLO
detector and a CNN classifier with ONNX Runtime; GitHub Pages serves the app and model files.

[Open Kranskan on GitHub Pages](https://couzzzn.github.io/kranskan/)

## Web app

On iOS, open Kranskan in Safari and choose **Share → Add to Home Screen**. On Android, open it in Chrome and
choose **Install app**. Wait for **Ready offline** before going offline, and allow camera access.

```sh
cd web
npm ci
npm run dev        # serves the app at /kranskan/
npm test           # also: npm run typecheck, npm run lint
```

The parity tests use the Python environment in `ml/.venv` (or `KRANSKAN_PYTHON`). Pushes to `master` are
deployed to GitHub Pages by [deploy-pages.yml](.github/workflows/deploy-pages.yml).

## Project structure

```
kranskan/
├── .github/      # GitHub Pages deployment
├── docs/         # Frontend integration notes
├── ml/           # Backend
│   ├── models/   #   Deployed models (TFLite + ONNX), labels, model_contract.json
│   ├── signrec/  #   Python reference pipeline (detector → crops → classifier)
│   ├── training/ #   Data preparation, training, evaluation, export
│   ├── samples/  #   Parity sample for the frontend
│   ├── tests/    #   pytest suite
│   └── data/     #   Datasets (git-ignored)
└── web/          # React PWA, tests and static build
```

## Backend quick start (Windows, Python 3.12)

```powershell
cd ml
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt

.venv\Scripts\python -m pytest
.venv\Scripts\python -m signrec photo.jpg --save annotated.jpg   # or --webcam
```

## Training

Datasets (not in the repo, downloaded into `ml/data/raw/`):

- [European Traffic Sign Collection](https://huggingface.co/datasets/dsilbermann/european_traffic_signs) –
  22k street scenes incl. Poland, used for both models:
  `.venv-train\Scripts\python -c "from huggingface_hub import snapshot_download; snapshot_download('dsilbermann/european_traffic_signs', repo_type='dataset', local_dir='data/raw/etsc')"`
- [GTSRB](https://benchmark.ini.rub.de/gtsrb_dataset.html) – classifier only
  (`GTSRB/Final_Training`, `GTSRB/Final_Test`, `GT-final_test.csv`).

```powershell
cd ml
py -3.12 -m venv .venv-train
.venv-train\Scripts\python -m pip install tensorflow-cpu albumentations pandas scikit-learn matplotlib ai-edge-litert opencv-python huggingface_hub ultralytics
.venv-train\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

**Classifier** (MobileNetV3-Small, 88 Polish sign codes + `Unknown`; classes in `training/classes.csv` and
`training/class_map.csv`):

```powershell
.venv-train\Scripts\python training\prepare_classifier_data.py
.venv-train\Scripts\python training\train_classifier.py
.venv-train\Scripts\python training\evaluate_classifier.py training\runs\classifier-<time> [--corrupt]
.venv-train\Scripts\python training\install_classifier.py training\runs\classifier-<time>
```

**Detector** (YOLOv8n, single class "sign"; train on a GPU, e.g. `training/robust_finetune_kaggle.ipynb`):

```powershell
.venv-train\Scripts\python training\prepare_detector_data.py
.venv-train\Scripts\python training\train_detector.py --device 0 [--weights models\sign_detector.pt --robust]
.venv-train\Scripts\python training\train_detector.py --export-only <path>\best.pt   # -> TFLite
.venv\Scripts\python training\evaluate_detector.py models\sign_detector.tflite <new>.tflite [--corrupt --limit 1000]
```

`--corrupt` evaluates under blur, fog, rain, snow, dusk, JPEG and bent signs (`training/corruptions.py`).

**After any model change**: export ONNX in the Python 3.11 export environment, bump `version` in
`models/model_contract.json`, regenerate `samples/synthetic_scene.expected.json`, run the tests, then
`npm run sync-models` in `web/`.

```powershell
py -3.11 -m venv .venv-export
.venv-export\Scripts\python -m pip install -r requirements-export.txt
.venv-export\Scripts\python training\export_onnx.py
```

## Status

- [x] Detector v3: recall 88% / precision 79% on test scenes; robust to blur, fog and rain.
- [x] Classifier v4: 96.7% test accuracy (91.8% INT8); robust to weather and bent plates.
- [x] Browser scanner (camera or photo) with settings and voice.
- [ ] Better detection of small / distant signs (recall 56% below 32 px).
- [ ] Synthetic training data from official Polish sign drawings.
- [ ] Measure speed on a physical iPhone and Android device (Settings → Show live timing).
