"""A raw-tensor LiteRT runner. TypeScript owns preprocessing and postprocessing."""
import struct
import sys

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter


mode, filename = sys.argv[1:]
if mode == "image":
    image = cv2.cvtColor(cv2.imread(filename), cv2.COLOR_BGR2RGB)
    height, width = image.shape[:2]
    sys.stdout.buffer.write(struct.pack("<II", width, height) + image.tobytes())
elif mode == "infer":
    model = Interpreter(model_path=filename)
    model.allocate_tensors()
    input_tensor = model.get_input_details()[0]
    output_tensor = model.get_output_details()[0]
    tensor = np.frombuffer(sys.stdin.buffer.read(), dtype=input_tensor["dtype"])
    model.set_tensor(input_tensor["index"], tensor.reshape(input_tensor["shape"]))
    model.invoke()
    output = model.get_tensor(output_tensor["index"])
    sys.stdout.buffer.write(output.tobytes())
else:
    raise ValueError(mode)
