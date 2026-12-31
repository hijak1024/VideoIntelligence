import json
import time
import re
from pathlib import Path

import cv2
import numpy as np
from rapidocr import RapidOCR

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "benchmarks" / "ocr"
OUTPUT.mkdir(parents=True, exist_ok=True)

labels = [
    "Roof Height: 12.50",
    "Window Width: 2.75",
    "Number of Floors: 8",
    "Geometry Nodes",
    "Building_Geo_01",
    "Subdivision Level: 3",
    "Rotation Z: 90.0"
]

image = np.full(
    (720, 1280, 3),
    42,
    dtype=np.uint8
)

for i, label in enumerate(labels):
    cv2.putText(
        image,
        label,
        (35, 65 + i * 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (235, 235, 235),
        1,
        cv2.LINE_AA
    )

synthetic = OUTPUT / "synthetic_ocr.png"
cv2.imwrite(str(synthetic), image)

print("Initializing RapidOCR...", flush=True)

started = time.perf_counter()
engine = RapidOCR()
initialization_seconds = time.perf_counter() - started


def recognize(path):
    started = time.perf_counter()

    result = engine(str(path))

    texts = getattr(result, "txts", None)
    scores = getattr(result, "scores", None)
    boxes = getattr(result, "boxes", None)

    if texts is None:
        texts = []

    entries = []

    for i, text in enumerate(texts):
        entries.append({
            "text": str(text),
            "confidence": (
                float(scores[i])
                if scores is not None else None
            ),
            "box": (
                np.asarray(boxes[i]).tolist()
                if boxes is not None else None
            )
        })

    return {
        "image": str(path),
        "elapsed_seconds": round(
            time.perf_counter() - started, 3
        ),
        "detections": entries
    }


def normalize(text):
    return re.sub(
        r"\s+", "",
        text.lower()
    )


synthetic_result = recognize(synthetic)

recognized = [
    normalize(x["text"])
    for x in synthetic_result["detections"]
]

checks = [
    {
        "expected": label,
        "passed": normalize(label) in recognized
    }
    for label in labels
]

native_results = []

cache = ROOT / "cache" / "native_frames"

for path in sorted(cache.glob("*.png"))[:4]:
    print("Analyzing:", path.name, flush=True)
    native_results.append(recognize(path))

report = {
    "backend": "RapidOCR",
    "initialization_seconds": round(
        initialization_seconds, 3
    ),
    "synthetic_benchmark": {
        "passed": sum(x["passed"] for x in checks),
        "total": len(checks),
        "checks": checks,
        "result": synthetic_result
    },
    "native_frame_results": native_results,
    "limitations": [
        "Synthetic text is not representative of every UI.",
        "Real-video OCR requires manual verification.",
        "Recognition confidence is not calibrated accuracy."
    ]
}

destination = OUTPUT / "results.json"

destination.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print(json.dumps(report, indent=2))
