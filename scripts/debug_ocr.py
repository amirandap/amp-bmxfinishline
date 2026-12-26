"""Show what the detector and the OCR engine see in still images of riders.

    python scripts/debug_ocr.py photo.jpg frames/*.png
    python scripts/debug_ocr.py --engine tesseract --no-yolo bib_closeup.jpg

For every rider it prints the bib the app would report plus the raw text read from larger
crops, so you can tell a bad crop from a bad read. The crops and an annotated copy of each
image are written to --out.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_config  # noqa: E402
from app.extractors.video.ingest import Frame  # noqa: E402
from app.core.ocr import extract_bib, get_ocr_engine  # noqa: E402
from app.core.types import Detection  # noqa: E402

MIN_PERSON_HEIGHT = 40
MIN_CROP_SIZE = 10
# (top, bottom) of each crop as a fraction of the rider's box
BODY_BANDS = {"chest": (0.10, 0.55), "belly": (0.35, 0.75), "full": (0.0, 1.0)}


def find_riders(model, image, confidence: float) -> list[Detection]:
    yolo = get_config().yolo
    found = model.detect(image, yolo.imgsz, [0], confidence, yolo.iou).tolist()
    return [
        Detection(i, x1, y1, x2, y2, score, int(kind))
        for i, (x1, y1, x2, y2, score, kind) in enumerate(found)
        if y2 - y1 >= MIN_PERSON_HEIGHT
    ]


def print_raw_readings(engine, label: str, crop, out_path: Path) -> None:
    if min(crop.shape[:2]) < MIN_CROP_SIZE:
        return
    cv2.imwrite(str(out_path), crop)
    for text, confidence in engine.read(crop):
        print(f"    {label:<6} {text!r}  {confidence:.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", nargs="+", type=Path, help="image files")
    parser.add_argument("--engine", choices=["easyocr", "paddleocr", "tesseract"],
                        help="default: ocr.engine in the config")
    parser.add_argument("--model", help="YOLOX model name or .onnx file (default: yolo.model in the config)")
    parser.add_argument("--confidence", type=float, default=0.25, help="detection threshold (default: 0.25)")
    parser.add_argument("--no-yolo", action="store_true", help="skip detection and treat each image as one rider")
    parser.add_argument("--out", type=Path, default=Path("data/outputs/debug_ocr"))
    args = parser.parse_args()

    config = get_config()
    ocr_config = config.ocr.model_copy(update={"engine": args.engine} if args.engine else {})
    engine = get_ocr_engine(ocr_config.engine)
    args.out.mkdir(parents=True, exist_ok=True)

    model = None
    if not args.no_yolo:
        from app.extractors.video.yolox import Yolox, find_weights

        weights = find_weights(args.model or config.yolo.model, config.yolo.weights_dir)
        model = Yolox(weights, config.yolo.device)

    unreadable = 0
    for path in args.images:
        image = cv2.imread(str(path))
        if image is None:
            print(f"{path}: cannot read this file as an image", file=sys.stderr)
            unreadable += 1
            continue

        height, width = image.shape[:2]
        if model is None:
            riders = [Detection(0, 0, 0, width, height, 1.0, 0)]
        else:
            riders = find_riders(model, image, args.confidence)
        print(f"\n{path}  ({width}x{height}, {len(riders)} rider(s))")

        annotated = image.copy()
        for i, rider in enumerate(riders):
            result = extract_bib([Frame(image, 0.0, 0)], rider, ocr_config)
            print(f"  rider {i}: bib={result.bib}  confidence={result.confidence:.2f}  candidates={result.candidates}")

            x1, x2 = max(0, int(rider.x1)), min(width, int(rider.x2))
            y1, y2 = max(0, int(rider.y1)), min(height, int(rider.y2))
            for label, (top, bottom) in BODY_BANDS.items():
                crop = image[y1 + int((y2 - y1) * top):y1 + int((y2 - y1) * bottom), x1:x2]
                print_raw_readings(engine, label, crop, args.out / f"{path.stem}_rider{i}_{label}.jpg")

            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(annotated, f"{i}: {result.bib or '?'}", (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imwrite(str(args.out / f"{path.stem}_annotated.jpg"), annotated)

    print(f"\nCrops and annotated images are in {args.out}/")
    if unreadable:
        sys.exit(1)


if __name__ == "__main__":
    main()
