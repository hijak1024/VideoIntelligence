import argparse
import json
import hashlib
import os
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

def analyze(video, interval=1.0):
    video = Path(video).resolve()

    if not video.is_file():
        raise FileNotFoundError(video)

    key = hashlib.sha256(
        str(video).encode() +
        str(video.stat().st_mtime_ns).encode() +
        str(video.stat().st_size).encode()
    ).hexdigest()[:16]

    output = Path(os.environ.get("VI_PROJECT_DIR", str(ROOT / "projects" / key))).resolve()
    frames_dir = output / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    from decode_probe import choose
    cap, decoder = choose(video)
    print("Decoder",decoder,flush=True)

    if not cap.isOpened():
        raise RuntimeError("Unable to decode video")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0:
        raise RuntimeError("Invalid FPS")

    stride = max(1, round(fps * interval))

    previous = None
    previous_hist = None
    previous_time = None
    observations = []
    cuts = []
    samples = []
    index = 0

    while True:
        ok, original = cap.read()

        if not ok:
            break

        timestamp = index / fps

        scale = min(1.0, 960 / original.shape[1])

        frame = cv2.resize(
            original,
            None,
            fx=scale,
            fy=scale
        )

        gray = cv2.cvtColor(
            frame, cv2.COLOR_BGR2GRAY
        )

        hsv = cv2.cvtColor(
            frame, cv2.COLOR_BGR2HSV
        )

        hist = cv2.calcHist(
            [hsv], [0, 1], None,
            [32, 32], [0, 180, 0, 256]
        )

        cv2.normalize(
            hist, hist,
            alpha=1,
            norm_type=cv2.NORM_L1
        )

        cut = False

        if previous_hist is not None:
            difference = cv2.compareHist(
                previous_hist,
                hist,
                cv2.HISTCMP_BHATTACHARYYA
            )

            cut = difference > 0.55

            if cut:
                cuts.append(round(timestamp, 3))

        if previous is not None and not cut:
            points = cv2.goodFeaturesToTrack(
                previous,
                maxCorners=400,
                qualityLevel=0.01,
                minDistance=8,
                blockSize=7
            )

            if points is not None and len(points) >= 8:
                tracked, status, _ = (
                    cv2.calcOpticalFlowPyrLK(
                        previous, gray,
                        points, None
                    )
                )

                if tracked is not None:
                    valid = status.reshape(-1) == 1

                    a = points.reshape(-1, 2)[valid]
                    b = tracked.reshape(-1, 2)[valid]

                    if len(a) >= 8:
                        matrix, inliers = (
                            cv2.estimateAffinePartial2D(
                                a, b,
                                method=cv2.RANSAC,
                                ransacReprojThreshold=3
                            )
                        )

                        if matrix is not None:
                            predicted = (
                                a @ matrix[:, :2].T
                                + matrix[:, 2]
                            )

                            residual = np.linalg.norm(
                                b - predicted, axis=1
                            )

                            displacement = np.linalg.norm(
                                b - a, axis=1
                            )

                            observations.append({
                                "time": round(timestamp, 3),
                                "previous_time": round(
                                    previous_time, 3
                                ),
                                "tracked_features": len(a),
                                "global_motion_px": [
                                    round(float(matrix[0, 2]), 3),
                                    round(float(matrix[1, 2]), 3)
                                ],
                                "median_motion_px": round(
                                    float(np.median(displacement)), 3
                                ),
                                "residual_motion_fraction": round(
                                    float(np.mean(residual > 3)), 3
                                ),
                                "global_fit_inlier_fraction": round(
                                    float(np.mean(inliers)), 3
                                )
                            })

        if index % stride == 0 or cut:
            name = f"frame_{index:08d}.jpg"
            path = frames_dir / name

            if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 90]):
                raise RuntimeError("Frame write failed: " + str(path))

            samples.append({
                "frame": index,
                "time": round(timestamp, 3),
                "image": str(path),
                "scene_change_candidate": cut
            })

        previous = gray
        previous_hist = hist
        previous_time = timestamp
        index += 1

        if index % 300 == 0:
            print(
                f"Processed {index}/{total} frames",
                flush=True
            )

    cap.release()
    if not index or not samples:
        raise RuntimeError("No decoded frames")

    report = {"decoder":decoder,
        "schema_version": "0.1",
        "source": str(video),
        "project_id": key,
        "fps": fps,
        "frames_processed": index,
        "duration_estimate": index / fps,
        "scene_change_candidates": cuts,
        "sampled_frames": samples,
        "motion_observations": observations,
        "limitations": [
            "Timestamps assume constant frame rate",
            "Global image motion is not a solved 3D camera",
            "Residual motion may include parallax",
            "Histogram changes are scene-cut candidates",
            "Object identities are not yet assigned"
        ]
    }

    destination = output / "visual_evidence.json"

    destination.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print(json.dumps({
        "project_id": key,
        "frames_processed": index,
        "sampled_frames": len(samples),
        "scene_change_candidates": len(cuts),
        "motion_observations": len(observations),
        "report": str(destination)
    }, indent=2))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument(
        "--interval", type=float, default=1.0
    )
    args = parser.parse_args()
    analyze(args.video, args.interval)
