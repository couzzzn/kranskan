import json
from pathlib import Path

from ai_edge_litert.interpreter import Interpreter

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
CONTRACT_PATH = MODELS_DIR / "model_contract.json"
CONTRACT = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))


def load_interpreter(model_path: Path) -> Interpreter:
    interpreter = Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    return interpreter
