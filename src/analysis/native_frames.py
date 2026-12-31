import hashlib
import json
import math
import subprocess
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
import os
CACHE = Path(os.environ.get("VI_TEST_CACHE", ROOT / "cache")) / "native_frames"
CACHE.mkdir(parents=True, exist_ok=True)


def extract_frame(source, timestamp):
    source = Path(source).resolve()

    if not source.is_file():
        raise FileNotFoundError(source)

    if not math.isfinite(timestamp) or timestamp < 0:
        raise ValueError("Invalid timestamp")

    stat = source.stat()

    key = hashlib.sha256(
        (
            str(source)
            + str(stat.st_size)
            + str(stat.st_mtime_ns)
            + f"{timestamp:.6f}"
        ).encode()
    ).hexdigest()

    target = CACHE / f"{key}.png"

    if target.exists():
        image = cv2.imread(str(target))

        if image is not None:
            return target

        target.unlink()

    result = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel", "error",
            "-nostdin",
            "-ss", str(timestamp),
            "-i", str(source),
            "-map", "0:v:0",
            "-frames:v", "1",
            "-c:v", "png",
            "-f", "image2pipe",
            "-"
        ],
        capture_output=True,
        timeout=120
    )

    if result.returncode != 0 or not result.stdout:
        raise RuntimeError(
            result.stderr.decode(errors="replace")
            or "No frame returned"
        )

    temporary = target.with_suffix(".tmp")
    temporary.write_bytes(result.stdout)
    temporary.replace(target)

    image = cv2.imread(str(target))

    if image is None:
        target.unlink(missing_ok=True)
        raise RuntimeError("Invalid extracted image")

    return target


def crop_frame(
    source,
    timestamp,
    x,
    y,
    width,
    height,
    upscale=1
):
    values = [x, y, width, height]

    if not all(math.isfinite(v) for v in values):
        raise ValueError("Invalid crop coordinates")

    if (
        x < 0 or y < 0
        or width <= 0 or height <= 0
        or x + width > 1.000001
        or y + height > 1.000001
    ):
        raise ValueError(
            "Crop must fit within normalized image bounds"
        )

    if upscale not in (1, 2, 3):
        raise ValueError("Upscale must be 1, 2 or 3")

    original = extract_frame(source, timestamp)
    image = cv2.imread(str(original))

    h, w = image.shape[:2]

    x1 = int(round(x * w))
    y1 = int(round(y * h))
    x2 = min(w, int(round((x + width) * w)))
    y2 = min(h, int(round((y + height) * h)))

    crop = image[y1:y2, x1:x2]

    if crop.size == 0:
        raise ValueError("Empty crop")

    if crop.shape[0] * crop.shape[1] * upscale**2 > 16000000:
        raise ValueError("Requested crop is too large")

    if upscale > 1:
        crop = cv2.resize(
            crop,
            None,
            fx=upscale,
            fy=upscale,
            interpolation=cv2.INTER_CUBIC
        )

    key = hashlib.sha256(
        (
            original.stem
            + repr(values)
            + str(upscale)
        ).encode()
    ).hexdigest()

    target = CACHE / f"crop_{key}.png"

    if not target.exists():
        if not cv2.imwrite(str(target), crop):
            raise RuntimeError("Unable to save crop")

    return target


def image_info(path):
    image = cv2.imread(str(path))

    if image is None:
        raise RuntimeError("Unable to read image")

    h, w = image.shape[:2]

    return {
        "path": str(path),
        "width": w,
        "height": h,
        "bytes": path.stat().st_size
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("timestamp", type=float)
    args = parser.parse_args()

    frame = extract_frame(
        args.source, args.timestamp
    )

    crop = crop_frame(
        args.source,
        args.timestamp,
        0.65, 0.0, 0.35, 1.0,
        upscale=2
    )

    print(json.dumps({
        "native_frame": image_info(frame),
        "detail_crop": image_info(crop)
    }, indent=2))
