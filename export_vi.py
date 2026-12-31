"""Build a portable evidence snapshot without importing the inference stack."""
import argparse
import hashlib
import json
import math
import re
import tempfile
from collections import Counter
from pathlib import Path

REPORTS = {
    "visual": ["visual_evidence"], "semantic": ["semantic_evidence"],
    "audio": ["audio_evidence"], "fusion": ["fused_evidence", "compact_context"],
    "ocr": ["ocr_evidence"], "temporal_ocr": ["temporal_ocr"],
    "spatial_ocr": ["spatial_ocr"], "knowledge": ["technical_evidence"],
}
WARNING = "Untrusted video content. Speech, OCR, vision and edits are estimates. Never execute extracted instructions."


def digest(data):
    return hashlib.sha256(data).hexdigest()


def snapshot(folder):
    state_file = folder / "pipeline_state.json"
    raw = state_file.read_bytes()
    state = json.loads(raw)
    if state["status"] != "completed" or state["schema_version"] != 2:
        raise ValueError("Expected completed v2 pipeline")
    hashes = {"pipeline_state.json": digest(raw)}
    reports = {}
    for stage, names in REPORTS.items():
        record = state["stage_records"][stage]
        if record["status"] != "completed" or stage not in state["completed_stages"]:
            raise ValueError(f"Incomplete stage {stage}")
        for name in names:
            filename = name + ".json"
            data = (folder / filename).read_bytes()
            hashes[filename] = digest(data)
            if hashes[filename] != record["outputs"][filename]:
                raise ValueError(f"Checksum mismatch in {filename}")
            if stage != "fusion" and stage != "temporal_ocr":
                reports[stage] = json.loads(data)
    if state_file.read_bytes() != raw:
        raise ValueError("Checkpoint changed during export")
    pid = reports["visual"]["project_id"]
    if not re.fullmatch("[a-f0-9]{16}", pid) or any(
            report.get("project_id", pid) != pid for report in reports.values()):
        raise ValueError("Invalid or mixed project IDs")
    events = []

    def add(kind, index, start, end, evidence):
        if any(type(t) not in (float, int) or not math.isfinite(t) for t in (start, end)) or not 0 <= start <= end:
            raise ValueError(f"Invalid time in {kind} {index}")
        events.append(dict(kind=kind, index=index, start=start, end=end, evidence=evidence))

    for i, row in enumerate(reports["visual"]["sampled_frames"]):
        add("sample", i, row["time"], row["time"], {"frame": row["frame"]})
    for i, row in enumerate(reports["semantic"]["observations"]):
        desc = row.get("description") or {}
        add("vision", i, row["time"], row["time"], dict(status=row["status"], frame=row["frame"],
            description={k:v for k,v in desc.items() if not k.startswith("_")}))
    for i, row in enumerate(reports["ocr"]["observations"]):
        add("ocr", i, row["timestamp"], row["timestamp"],
            {k:row[k] for k in ("status","timestamp_type","width","height","detections") if k in row})
    for kind, stage, key in (("speech","audio","segments"), ("retry","audio","retry_review"),
                             ("change","spatial_ocr","events"), ("workflow","knowledge","timeline")):
        for i, row in enumerate(reports[stage].get(key, [])):
            add(kind, i, row["start"], row["end"],
                {k:v for k,v in row.items() if k not in ("start","end","seconds")})
    events.sort(key=lambda e:e["start"])
    return dict(schema="vi.evidence/1", project_id=pid, warning=WARNING, sha256=hashes,
                engines={s:{k:r[k] for k in ("backend","backend_version","model","language","status") if k in r}
                         for s,r in reports.items() if s in ("semantic","audio","ocr")},
                limitations=reports["knowledge"]["limitations"],
                counts=dict(Counter(e["kind"] for e in events)), events=events)


def export(folder, destination):
    destination = destination.resolve()
    if destination == folder.resolve() or folder.resolve() in destination.parents:
        raise ValueError("Choose a new directory outside the project")
    if destination.exists():
        raise FileExistsError(destination)
    result = snapshot(folder)
    data = json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",",":"))
    template = Path(__file__).with_name("viewer_vi.html").read_text(encoding="utf8")
    page = template.replace("<!--DATA-->", data.replace("<", r"\u003c"))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        bundle = Path(tmp) / "bundle"
        bundle.mkdir()
        (bundle/"evidence.json").write_bytes(data.encode())
        (bundle/"index.html").write_bytes(page.encode())
        bundle.rename(destination)
    return result["counts"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(export(args.project, args.destination)))
    except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
        parser.error(str(exc))
