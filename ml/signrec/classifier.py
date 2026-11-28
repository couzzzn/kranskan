from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from signrec.config import CONTRACT, MODELS_DIR, load_interpreter


@dataclass(frozen=True)
class Classification:
    class_id: int
    label: str
    score: float


class SignClassifier:
    def __init__(self, model_path: Path | None = None, labels_path: Path | None = None,
                 int8: bool = False, config: dict = CONTRACT["classifier"]):
        self.config = config
        model_path = model_path or MODELS_DIR / config["file_int8" if int8 else "file"]
        labels_path = labels_path or MODELS_DIR / config["labels_file"]
        self.labels = [line.strip() for line in labels_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.interpreter = load_interpreter(model_path)
        self._input = self.interpreter.get_input_details()[0]
        self._output = self.interpreter.get_output_details()[0]
        _, self.input_h, self.input_w, _ = (int(v) for v in self._input["shape"])

    def classify(self, crop_bgr: np.ndarray) -> Classification:
        image = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB) if self.config["input"]["channel_order"] == "RGB" else crop_bgr
        x = cv2.resize(image, (self.input_w, self.input_h), interpolation=cv2.INTER_AREA)[None].astype(np.float32) / 255.0

        if self._input["dtype"] == np.int8:
            in_scale, in_zero = self._input["quantization"]
            x = np.clip(np.round(x / in_scale + in_zero), -128, 127).astype(np.int8)

        self.interpreter.set_tensor(self._input["index"], x)
        self.interpreter.invoke()
        probs = self.interpreter.get_tensor(self._output["index"])[0]

        if self._output["dtype"] == np.int8:
            out_scale, out_zero = self._output["quantization"]
            probs = (probs.astype(np.float32) - out_zero) * out_scale

        class_id = int(probs.argmax())
        return Classification(class_id, self.labels[class_id], float(probs[class_id]))
