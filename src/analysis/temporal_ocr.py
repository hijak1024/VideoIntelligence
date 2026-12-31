import argparse
import json
import re
from collections import Counter
from pathlib import Path

def normalize(text):
    return re.sub(
        r"\s+", " ", text.strip()
    ).casefold()


def analyze(project):
    project = Path(project).resolve()

    report = json.loads(
        (project / "ocr_evidence.json")
        .read_text(encoding="utf-8-sig")
    )

    frames = sorted(
        [
            x for x in report["observations"]
            if x.get("status") == "ok"
        ],
        key=lambda x: x["timestamp"]
    )

    frequency = Counter()
    frame_maps = []

    for frame in frames:
        entries = {}

        for item in frame["detections"]:
            confidence = item.get("confidence")

            if confidence is None or confidence < 0.8:
                continue

            key = normalize(item["text"])

            if not key:
                continue

            previous = entries.get(key)

            if (
                previous is None
                or confidence > previous["confidence"]
            ):
                entries[key] = item

        frequency.update(entries.keys())
        frame_maps.append(entries)

    persistent = {
        key for key, count in frequency.items()
        if count >= max(2, len(frames) * 0.8)
    }

    events = []

    for i in range(1, len(frames)):
        before = frame_maps[i - 1]
        after = frame_maps[i]

        added = sorted(
            set(after) - set(before) - persistent
        )

        removed = sorted(
            set(before) - set(after) - persistent
        )

        events.append({
            "start": frames[i - 1]["timestamp"],
            "end": frames[i]["timestamp"],
            "added": [after[k] for k in added],
            "removed": [before[k] for k in removed],
            "change_count": len(added) + len(removed),
            "before_image": frames[i - 1]["native_image"],
            "after_image": frames[i]["native_image"],
            "evidence_type": "ocr_text_difference"
        })

    result = {
        "schema_version": "0.1",
        "project_id": report["project_id"],
        "frames": len(frames),
        "total_detections": sum(
            len(f["detections"]) for f in frames
        ),
        "unique_normalized_labels": len(frequency),
        "persistent_labels": sorted(persistent),
        "events": events,
        "limitations": [
            "Text differences do not prove user actions.",
            "OCR errors can create false changes.",
            "Repeated labels at different positions are collapsed.",
            "Changes between sampled frames may be missed."
        ]
    }

    output = project / "temporal_ocr.json"

    output.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8"
    )

    summary = {
        "frames": len(frames),
        "total_detections": result["total_detections"],
        "unique_labels": len(frequency),
        "persistent_labels": len(persistent),
        "transitions": len(events),
        "highest_activity": [
            {
                "start": e["start"],
                "end": e["end"],
                "changes": e["change_count"],
                "added": [
                    x["text"] for x in e["added"][:12]
                ],
                "removed": [
                    x["text"] for x in e["removed"][:12]
                ]
            }
            for e in sorted(
                events,
                key=lambda x: -x["change_count"]
            )[:5]
        ],
        "output": str(output)
    }

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("project")
    args = parser.parse_args()

    analyze(args.project)
