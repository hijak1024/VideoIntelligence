import argparse
import hashlib
import importlib.metadata
import json
import time
import sys
from pathlib import Path

import cv2
import numpy as np

from rapidocr import RapidOCR
from native_frames import extract_frame

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sampling import timestamps_for
import os
CACHE = Path(os.environ.get("VI_TEST_CACHE", ROOT / "cache")) / "ocr"
CACHE.mkdir(parents=True, exist_ok=True)

VERSION = importlib.metadata.version("rapidocr")


def load(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def save(path, data):
    import uuid
    temporary = path.with_suffix("." + uuid.uuid4().hex + ".tmp")

    temporary.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8"
    )

    temporary.replace(path)


def recognize(engine, path):
    key = hashlib.sha256(
        path.read_bytes()
        + VERSION.encode()
        + b"ocr-schema-1"
    ).hexdigest()

    cached = CACHE / f"{key}.json"

    if cached.exists():
        return load(cached), True

    image = cv2.imread(str(path))

    if image is None:
        raise RuntimeError("Unreadable image")

    height, width = image.shape[:2]

    result = engine()(str(path))

    texts = getattr(result, "txts", None)
    scores = getattr(result, "scores", None)
    boxes = getattr(result, "boxes", None)

    entries = []

    if texts is not None:
        for i, text in enumerate(texts):
            box = None

            if boxes is not None:
                box = np.asarray(
                    boxes[i],
                    dtype=float
                ).tolist()

            normalized = None

            if box is not None:
                normalized = [
                    [
                        round(x / width, 6),
                        round(y / height, 6)
                    ]
                    for x, y in box
                ]

            entries.append({
                "text": str(text),
                "confidence": (
                    float(scores[i])
                    if scores is not None else None
                ),
                "pixel_box": box,
                "normalized_box": normalized
            })

    data = {
        "width": width,
        "height": height,
        "detections": entries
    }

    save(cached, data)

    return data, False


def analyze(project, detail=0):
    project = Path(project).resolve()

    fused = load(project / "fused_evidence.json")
    source = Path(fused["source"])

    timestamps = timestamps_for(fused, load(project / "visual_evidence.json"), detail)

    from resources_vi import budget
    import threading
    from concurrent.futures import ThreadPoolExecutor
    local = threading.local()
    resources = budget()

    def engine():
        if not hasattr(local, "ocr"):
            local.ocr = RapidOCR(params={
                "EngineConfig.onnxruntime.intra_op_num_threads": 3,
                "EngineConfig.onnxruntime.inter_op_num_threads": 1,
            })
        return local.ocr

    def process(timestamp):
        start = time.perf_counter()
        try:
            frame = extract_frame(source, timestamp)
            extracted = time.perf_counter()
            result, cached = recognize(engine, frame)
            return dict(timestamp=timestamp, timestamp_type="requested", status="ok",
                        native_image=str(frame), cached=cached,
                        frame_seconds=round(extracted-start,5),
                        recognition_seconds=round(time.perf_counter()-extracted,5), **result)
        except Exception as exc:
            return dict(timestamp=timestamp, status="failed", error=repr(exc))

    started = time.perf_counter()
    output = project / "ocr_evidence.json"
    with ThreadPoolExecutor(max_workers=resources["workers"]) as pool:
        unique = list(dict.fromkeys(timestamps))
        results = dict(zip(unique, pool.map(process, unique)))
        observations = [results[t] for t in timestamps]
        failures = sum(x["status"]!="ok" for x in observations)
        cache_hits = sum(bool(x.get("cached")) for x in observations)
        report = {"resources":resources,
            "schema_version": "0.1",
            "project_id": fused["project_id"],
            "source": str(source),
            "backend": "RapidOCR",
            "backend_version": VERSION,
            "requested_frames": len(timestamps),
            "completed_frames": len(observations),
            "cache_hits": cache_hits,
            "failures": failures,
            "elapsed_seconds": round(
                time.perf_counter() - started, 3
            ),
            "observations": observations,
            "limitations": [
                "OCR text requires verification.",
                "Confidence is not calibrated accuracy.",
                "Timestamps are requested seek positions.",
                "Unsampled frames are not evaluated."
            ]
        }

        save(output, report)

    print(json.dumps({
        "report": str(output),
        "frames": len(observations),
        "cache_hits": cache_hits,
        "failures": failures,
        "detections": sum(
            len(x.get("detections", []))
            for x in observations
        ),
        "elapsed_seconds": round(
            time.perf_counter() - started, 3
        )
    }, indent=2))

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("project")
    parser.add_argument("--detail", type=int, default=0)
    args = parser.parse_args()

    analyze(args.project, args.detail)
