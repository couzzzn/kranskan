"""Install a trained classifier run into ml/models and update model_contract.json.

Copies the float/INT8 TFLite models and labels.txt, writes the new input/output shapes, RGB channel
order and INT8 quantization parameters into the contract and bumps its version.
Afterwards: re-export ONNX (export_onnx.py), regenerate samples/synthetic_scene.expected.json, run tests.

Usage (from ml/):
    .venv-train\\Scripts\\python training\\install_classifier.py training\\runs\\classifier-YYYYMMDD-HHMMSS
"""
import argparse
import json
import re
import shutil
from pathlib import Path

from ai_edge_litert.interpreter import Interpreter

MODELS = Path(__file__).resolve().parent.parent / "models"


def tensor_info(path: Path) -> tuple[dict, dict]:
    interpreter = Interpreter(model_path=str(path))
    return interpreter.get_input_details()[0], interpreter.get_output_details()[0]


def compact_json(data: dict) -> str:
    """Pretty JSON with short scalar arrays kept on one line (matches the existing contract style)."""
    text = json.dumps(data, indent=2, ensure_ascii=False)
    return re.sub(r"\[\s*([^\[\]{}]*?)\s*\]",
                  lambda m: "[" + ", ".join(part.strip() for part in m.group(1).split(",")) + "]", text) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    args = p.parse_args()

    contract_path = MODELS / "model_contract.json"
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    cls = contract["classifier"]

    for name in ("sign_classifier.tflite", "sign_classifier_int8.tflite"):
        shutil.copyfile(args.run / name, MODELS / {"sign_classifier.tflite": cls["file"],
                                                   "sign_classifier_int8.tflite": cls["file_int8"]}[name])
    shutil.copyfile(args.run / "labels.txt", MODELS / cls["labels_file"])

    float_in, float_out = tensor_info(MODELS / cls["file"])
    q_in, q_out = tensor_info(MODELS / cls["file_int8"])
    cls["input"]["shape"] = [int(v) for v in float_in["shape"]]
    cls["input"]["channel_order"] = "RGB"
    cls["output"]["shape"] = [int(v) for v in float_out["shape"]]
    for key, detail in (("input", q_in), ("output", q_out)):
        scale, zero_point = detail["quantization"]
        cls["int8"][key] = {"dtype": "int8", "scale": float(scale), "zero_point": int(zero_point)}
    contract["version"] += 1

    contract_path.write_text(compact_json(contract), encoding="utf-8")
    print(f"Installed {args.run.name}; contract v{contract['version']}, "
          f"input {cls['input']['shape']}, {cls['output']['shape'][1]} classes.")
    print("Next: export_onnx.py (export env), regenerate samples/synthetic_scene.expected.json, run tests.")


if __name__ == "__main__":
    main()
