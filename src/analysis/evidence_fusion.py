import argparse
import json
import re
from pathlib import Path
from collections import Counter
from bisect import bisect_left

import numpy as np

def load(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )

def normalize(text):
    return re.sub(
        r"\s+", " ", text.lower().strip()
    )

def fuse(project):
    project = Path(project).resolve()

    visual = load(
        project / "visual_evidence.json"
    )

    semantic = load(
        project / "semantic_evidence.json"
    )

    observations = [
        item for item in semantic["observations"]
        if item["status"] == "ok"
    ]

    observations.sort(key=lambda item: item["time"])

    motion = visual.get("motion_observations", [])
    motion_times = [m["time"] for m in motion]
    ordered = all(a <= b for a,b in zip(motion_times,motion_times[1:]))

    duration = visual["duration_estimate"]

    labels = Counter()
    objects = Counter()
    concepts = Counter()
    uncertainties = Counter()

    timeline = []
    previous_labels = set()

    for i, observation in enumerate(observations):
        description = observation["description"]

        start = observation["time"]

        end = (
            observations[i + 1]["time"]
            if i + 1 < len(observations)
            else duration
        )

        current_labels = {
            normalize(v)
            for v in description.get("visible_text", [])
        }

        labels.update(current_labels)

        objects.update(
            normalize(v)
            for v in description.get("visible_objects", [])
        )

        concepts.update(
            normalize(v)
            for v in description.get(
                "technical_workflow_evidence", []
            )
        )

        uncertainties.update(
            normalize(v)
            for v in description.get("uncertainties", [])
        )

        segment_motion = (motion[bisect_left(motion_times,start):bisect_left(motion_times,end)]
                          if ordered else [m for m in motion if start <= m["time"] < end])

        entry = {
            "start": start,
            "end": round(end, 3),
            "observation_time": start,
            "scene": description.get(
                "scene_description", ""
            ),
            "new_text_candidates": sorted(
                current_labels - previous_labels
            ),
            "visible_objects": description.get(
                "visible_objects", []
            ),
            "possible_workflow": description.get(
                "technical_workflow_evidence", []
            ),
            "uncertainties": description.get(
                "uncertainties", []
            ),
            "evidence_image": observation["image"],
            "evidence_type": "model_reported_frame_state",
            "visual_change": observation.get(
                "visual_change"
            )
        }

        if segment_motion:
            residual = [
                m["residual_motion_fraction"]
                for m in segment_motion
            ]

            movement = [
                m["median_motion_px"]
                for m in segment_motion
            ]

            entry["measured_image_motion"] = {
                "samples": len(segment_motion),
                "median_px": round(
                    float(np.median(movement)), 3
                ),
                "peak_px": round(
                    float(np.max(movement)), 3
                ),
                "peak_residual_fraction": round(
                    float(np.max(residual)), 3
                )
            }

        timeline.append(entry)
        previous_labels = current_labels

    result = {
        "schema_version": "0.3",
        "project_id": visual["project_id"],
        "source": visual["source"],
        "duration_seconds": duration,
        "semantic_model": semantic["model"],
        "coverage": {
            "decoded_frames": visual["frames_processed"],
            "semantic_observations": len(observations),
            "failed_observations": semantic["failures"],
            "audio_available": False
        },
        "recurring_text_candidates": labels.most_common(30),
        "recurring_objects": objects.most_common(20),
        "workflow_candidates": concepts.most_common(20),
        "reported_uncertainties": uncertainties.most_common(20),
        "timeline": timeline,
        "limitations": [
            "Model observations are not verified facts",
            "Repeated OCR claims may still be incorrect",
            "Frame states do not establish user actions",
            "Timeline intervals are indexing windows",
            "Image motion does not establish 3D motion",
            "Audio has not been integrated"
        ]
    }

    destination = project / "fused_evidence.json"

    destination.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8"
    )

    compact = json.dumps(
        result,
        separators=(",", ":"),
        ensure_ascii=False
    )

    compact_path = project / "compact_context.json"

    compact_path.write_text(
        compact,
        encoding="utf-8"
    )

    original_size = sum(
        (project / name).stat().st_size
        for name in [
            "visual_evidence.json",
            "semantic_evidence.json"
        ]
    )

    compact_size = compact_path.stat().st_size

    print(json.dumps({
        "project_id": visual["project_id"],
        "timeline_entries": len(timeline),
        "original_bytes": original_size,
        "compact_bytes": compact_size,
        "compression_percent": round(
            100 * (1 - compact_size / original_size), 2
        ),
        "fused_report": str(destination),
        "compact_context": str(compact_path)
    }, indent=2))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("project")
    args = parser.parse_args()
    fuse(args.project)
