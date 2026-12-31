import base64
import json
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pynvml

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "benchmarks" / "vision"
OUTPUT.mkdir(parents=True, exist_ok=True)

VIDEO = OUTPUT / "synthetic_test.mp4"
MODELS = [
    "qwen3-vl:8b-instruct",
    "qwen3-vl:8b"
]

def gpu_memory():
    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        result = {
            "used_mib": round(info.used / 1048576),
            "free_mib": round(info.free / 1048576)
        }
        pynvml.nvmlShutdown()
        return result
    except Exception as exc:
        return {"error": str(exc)}

def create_video():
    width, height, fps = 640, 360, 12
    writer = cv2.VideoWriter(
        str(VIDEO),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not writer.isOpened():
        raise RuntimeError("Video writer failed")

    for i in range(120):
        frame = np.full(
            (height, width, 3),
            235,
            dtype=np.uint8
        )

        x = 65 + int(i * 3.8)

        cv2.circle(
            frame,
            (x, 110),
            35,
            (0, 0, 255),
            -1
        )

        cv2.rectangle(
            frame,
            (260, 210),
            (360, 310),
            (255, 0, 0),
            -1
        )

        if i >= 60:
            points = np.array([
                [480, 190],
                [430, 300],
                [530, 300]
            ], np.int32)

            cv2.fillPoly(
                frame,
                [points],
                (0, 180, 0)
            )

        cv2.putText(
            frame,
            "VIDEO TEST 42",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 0),
            2
        )

        writer.write(frame)

    writer.release()

def extract_frames():
    cap = cv2.VideoCapture(str(VIDEO))
    frames = []

    for timestamp in [1, 3, 6, 9]:
        cap.set(
            cv2.CAP_PROP_POS_MSEC,
            timestamp * 1000
        )

        ok, frame = cap.read()

        if not ok:
            raise RuntimeError(
                f"Frame extraction failed at {timestamp}s"
            )

        path = OUTPUT / f"frame_{timestamp}s.jpg"
        cv2.imwrite(str(path), frame)

        frames.append(
            base64.b64encode(
                path.read_bytes()
            ).decode("ascii")
        )

    cap.release()
    return frames

def request_ollama(payload):
    request = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )

    with urllib.request.urlopen(
        request,
        timeout=600
    ) as response:
        return json.load(response)

def benchmark(model, images):
    print(f"\nTesting {model}", flush=True)

    before = gpu_memory()
    started = time.perf_counter()

    prompt = """
These four images are chronological video frames
at 1, 3, 6 and 9 seconds.

Analyze them as a sequence.

Return a JSON object containing:
- moving_object
- movement_direction
- stationary_objects
- newly_appearing_objects
- first_observed_appearance_seconds
- visible_text
- confidence
- uncertainties

Describe only what is visible.
Do not invent objects or events.
"""

    result = request_ollama({
        "model": model,
        "messages": [{
            "role": "user",
            "content": prompt,
            "images": images
        }],
        "stream": False,
        "format": "json",
        "keep_alive": 0,
        "options": {
            "temperature": 0,
            "num_ctx": 8192,
            "num_predict": 1024
        }
    })

    elapsed = time.perf_counter() - started
    content = result.get("message", {}).get("content", "")

    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        parsed = {"unparsed_response": content}

    record = {
        "model": model,
        "elapsed_seconds": round(elapsed, 2),
        "gpu_before": before,
        "gpu_after": gpu_memory(),
        "prompt_tokens": result.get("prompt_eval_count"),
        "output_tokens": result.get("eval_count"),
        "response": parsed
    }

    print(json.dumps(record, indent=2), flush=True)
    return record

create_video()
images = extract_frames()

report = {
    "test_video": str(VIDEO),
    "sample_timestamps": [1, 3, 6, 9],
    "ground_truth": {
        "moving_object": "red circle",
        "movement_direction": "left to right",
        "stationary_object": "blue square",
        "new_object": "green triangle",
        "actual_appearance_seconds": 5,
        "first_sample_showing_new_object": 6,
        "visible_text": "VIDEO TEST 42"
    },
    "results": []
}

for model in MODELS:
    try:
        report["results"].append(
            benchmark(model, images)
        )
    except Exception as exc:
        error = {
            "model": model,
            "error": str(exc)
        }
        report["results"].append(error)
        print(json.dumps(error, indent=2))

    (OUTPUT / "results.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

print("\nBENCHMARK COMPLETE")
print(OUTPUT / "results.json")
