"""Convert the TFLite models in ml/models/ to ONNX for the web app (onnxruntime-web).

The conversion keeps NHWC input/output shapes, dtypes and INT8 quantization identical to the
TFLite files, so model_contract.json and the pre/post-processing stay the same.

Run in the export environment (tf2onnx needs an older TensorFlow than the runtime env):
    py -3.11 -m venv .venv-export
    .venv-export\\Scripts\\python -m pip install -r requirements-export.txt
    .venv-export\\Scripts\\python training\\export_onnx.py
"""
import json
from pathlib import Path

import onnx
import tf2onnx

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
OPSET = 17


def convert(tflite_name: str) -> None:
    onnx_name = Path(tflite_name).with_suffix(".onnx").name
    model, _ = tf2onnx.convert.from_tflite(str(MODELS_DIR / tflite_name), opset=OPSET)
    # tf2onnx makes some batch dims dynamic; pin them to 1 so shapes match the contract exactly.
    for value in [*model.graph.input, *model.graph.output]:
        value.type.tensor_type.shape.dim[0].dim_value = 1
    model.producer_name = "kranskan"
    model.producer_version = ""
    onnx.checker.check_model(model)
    onnx.save(model, MODELS_DIR / onnx_name)
    print(f"{tflite_name} -> {onnx_name}")


def main():
    contract = json.loads((MODELS_DIR / "model_contract.json").read_text(encoding="utf-8"))
    for name in (contract["detector"]["file"], contract["classifier"]["file"], contract["classifier"]["file_int8"]):
        convert(name)
    print("Make sure model_contract.json lists the *_onnx files, and bump its version.")


if __name__ == "__main__":
    main()
