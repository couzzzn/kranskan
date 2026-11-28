"""
Usage:
    python -m signrec IMAGE [--save OUT.jpg] [--int8]   # prints JSON result
    python -m signrec --webcam [--camera 0] [--int8]    # live preview, press q to quit
"""
import argparse
import json
import sys
from dataclasses import asdict

import cv2
import numpy as np

from signrec import SignClassifier, SignRecognizer
from signrec.pipeline import FrameResult


def draw(image: np.ndarray, result: FrameResult) -> np.ndarray:
    out = image.copy()
    h, w = out.shape[:2]
    for s in result.signs:
        x1, y1, x2, y2 = int(s.box[0] * w), int(s.box[1] * h), int(s.box[2] * w), int(s.box[3] * h)
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(out, f"{s.label} {s.class_score:.0%}", (x1, max(y1 - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(out, f"{result.total_ms:.0f} ms", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return out


def to_json(result: FrameResult) -> dict:
    return {**asdict(result), "total_ms": result.total_ms}


def main() -> int:
    parser = argparse.ArgumentParser(prog="signrec", description="Run road sign recognition.")
    parser.add_argument("image", nargs="?", help="Path to an image file")
    parser.add_argument("--save", help="Save annotated image to this path")
    parser.add_argument("--webcam", action="store_true", help="Run on a live camera feed")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--int8", action="store_true", help="Use the INT8-quantized classifier")
    args = parser.parse_args()

    if not args.image and not args.webcam:
        parser.error("provide IMAGE or --webcam")

    recognizer = SignRecognizer(classifier=SignClassifier(int8=args.int8))

    if args.webcam:
        cap = cv2.VideoCapture(args.camera)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            cv2.imshow("signrec", draw(frame, recognizer.recognize(frame)))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cap.release()
        cv2.destroyAllWindows()
        return 0

    image = cv2.imread(args.image)
    if image is None:
        print(f"Cannot read image: {args.image}", file=sys.stderr)
        return 1
    result = recognizer.recognize(image)
    print(json.dumps(to_json(result), indent=2))
    if args.save:
        cv2.imwrite(args.save, draw(image, result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
