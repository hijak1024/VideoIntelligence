import cv2
import json
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VIDEO = ROOT / "benchmarks/vision/synthetic_test.mp4"
OUTPUT = ROOT / "benchmarks/vision/motion_results.json"

cap = cv2.VideoCapture(str(VIDEO))

if not cap.isOpened():
    raise RuntimeError("Cannot open benchmark video")

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    raise RuntimeError("Invalid video frame rate")

tracks = {
    "red": [],
    "blue": [],
    "green": []
}

frame_index = 0

while True:
    ok, frame = cap.read()

    if not ok:
        break

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    masks = {
        "red": cv2.bitwise_or(
            cv2.inRange(hsv, (0, 100, 100), (10, 255, 255)),
            cv2.inRange(hsv, (170, 100, 100), (179, 255, 255))
        ),
        "blue": cv2.inRange(
            hsv, (100, 100, 100), (140, 255, 255)
        ),
        "green": cv2.inRange(
            hsv, (35, 100, 60), (90, 255, 255)
        )
    }

    for name, mask in masks.items():
        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        if not contours:
            continue

        contour = max(contours, key=cv2.contourArea)

        if cv2.contourArea(contour) < 100:
            continue

        moments = cv2.moments(contour)

        if moments["m00"] == 0:
            continue

        x = moments["m10"] / moments["m00"]
        y = moments["m01"] / moments["m00"]

        tracks[name].append({
            "time": round(frame_index / fps, 3),
            "x": round(x, 2),
            "y": round(y, 2)
        })

    frame_index += 1

cap.release()

summary = {}

for name, points in tracks.items():
    if not points:
        summary[name] = {"detected": False}
        continue

    first = points[0]
    last = points[-1]

    dx = last["x"] - first["x"]
    dy = last["y"] - first["y"]

    distance = float(np.hypot(dx, dy))

    summary[name] = {
        "detected": True,
        "first_seen_seconds": first["time"],
        "last_seen_seconds": last["time"],
        "observations": len(points),
        "start_position": [first["x"], first["y"]],
        "end_position": [last["x"], last["y"]],
        "displacement_pixels": round(distance, 2),
        "moving": distance > 10,
        "direction": (
            "left to right" if dx > 10
            else "right to left" if dx < -10
            else "stationary or vertical"
        )
    }

checks = {
    "red_detected": summary["red"]["detected"],
    "red_moving": summary["red"].get("moving", False),
    "red_direction_correct": (
        summary["red"].get("direction") == "left to right"
    ),
    "blue_detected": summary["blue"]["detected"],
    "blue_stationary": (
        summary["blue"].get("moving") is False
    ),
    "green_detected": summary["green"]["detected"],
    "green_appearance_correct": (
        abs(summary["green"].get(
            "first_seen_seconds", -100
        ) - 5.0) <= 1 / fps
    )
}

result = {
    "video": str(VIDEO),
    "fps": fps,
    "frames_processed": frame_index,
    "observations": summary,
    "checks": checks,
    "passed": sum(checks.values()),
    "total": len(checks)
}

OUTPUT.write_text(
    json.dumps(result, indent=2),
    encoding="utf-8"
)

print(json.dumps(result, indent=2))

raise SystemExit(0 if all(checks.values()) else 1)
