import json
import re
import math
from path_policy import confined, media_path
from pathlib import Path

try:
    from mcp.server.mcpserver import MCPServer as FastMCP, Image
except ModuleNotFoundError as exc:
    if exc.name != "mcp.server.mcpserver": raise
    from mcp.server.fastmcp import FastMCP, Image

ROOT = Path(__file__).resolve().parents[2]

mcp = FastMCP("VideoIntelligence")

PROJECT_ROOTS = [
    ROOT / "projects",
    ROOT / "src" / "projects"
]

def load(path):
    path = Path(path).resolve()
    if not any(path.is_relative_to(root.resolve()) and root.resolve().is_relative_to(ROOT) for root in PROJECT_ROOTS):
        raise ValueError("Evidence outside project roots")
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )

def discover():
    projects = {}

    for root in PROJECT_ROOTS:
        if not root.exists():
            continue

        for folder in sorted(root.iterdir()):
            report = folder / "fused_evidence.json"

            if folder.is_dir() and not folder.is_symlink() and root.resolve().is_relative_to(ROOT) and report.is_file() and report.resolve().is_relative_to(folder.resolve()):
                projects.setdefault(folder.name, report)

    return projects

def validate_project_id(project_id):
    if not re.fullmatch(
        r"[A-Za-z0-9_-]{1,128}", project_id
    ):
        raise ValueError("Invalid project ID")

def get_report(project_id):
    validate_project_id(project_id)
    projects = discover()

    if project_id not in projects:
        raise ValueError("Unknown video project")

    path = projects[project_id]

    return load(path), path.parent

def brief(entry):
    return {
        "time": entry["observation_time"],
        "scene": entry["scene"],
        "text_candidates": entry.get(
            "new_text_candidates", []
        ),
        "workflow_candidates": entry.get(
            "possible_workflow", []
        ),
        "uncertainties": entry.get(
            "uncertainties", []
        ),
        "evidence_type": "unverified_model_observation"
    }

def validate_time(value):
    if not math.isfinite(value) or value < 0:
        raise ValueError("Invalid timestamp")

@mcp.tool()
def list_videos() -> list[dict]:
    """List locally analyzed video projects."""

    results = []

    for project_id, path in discover().items():
        data = load(path)

        results.append({
            "project_id": project_id,
            "source": Path(data["source"]).name,
            "duration_seconds": data["duration_seconds"],
            "coverage": data["coverage"]
        })

    return results

@mcp.tool()
def get_video_summary(project_id: str) -> dict:
    """Retrieve compact context without the full timeline."""

    data, _ = get_report(project_id)

    return {
        "project_id": project_id,
        "duration_seconds": data["duration_seconds"],
        "coverage": data["coverage"],
        "text_candidates": data[
            "recurring_text_candidates"
        ][:15],
        "objects": data["recurring_objects"][:12],
        "workflow_candidates": data[
            "workflow_candidates"
        ][:12],
        "limitations": data["limitations"]
    }

@mcp.tool()
def search_video(
    project_id: str,
    query: str,
    limit: int = 5
) -> dict:
    """Search timestamped video observations by keywords."""

    data, _ = get_report(project_id)

    terms = set(re.findall(
        r"[a-z0-9]+", query.lower()
    ))

    if not terms:
        raise ValueError("Search query is empty")

    limit = max(1, min(limit, 20))
    results = []

    for entry in data["timeline"]:
        item = brief(entry)

        text = json.dumps(item).lower()
        words = set(re.findall(r"[a-z0-9]+", text))

        score = len(terms & words) / len(terms)

        if score > 0:
            results.append({
                "score": round(score, 3),
                **item
            })

    results.sort(
        key=lambda x: (-x["score"], x["time"])
    )

    return {
        "query": query,
        "matches": results[:limit],
        "limitations": data["limitations"]
    }

@mcp.tool()
def get_video_segment(
    project_id: str,
    start: float,
    end: float,
    limit: int = 12
) -> dict:
    """Retrieve observations overlapping a time range."""

    validate_time(start)
    validate_time(end)

    if end < start:
        raise ValueError("End must follow start")

    data, _ = get_report(project_id)

    limit = max(1, min(limit, 30))

    matches = [
        brief(entry)
        for entry in data["timeline"]
        if entry["end"] > start
        and entry["start"] <= end
    ]

    return {
        "start": start,
        "end": end,
        "observations": matches[:limit],
        "truncated": len(matches) > limit,
        "limitations": data["limitations"]
    }

@mcp.tool()
def get_video_frame(
    project_id: str,
    timestamp: float
) -> Image:
    """Return the nearest indexed semantic reference image."""

    validate_time(timestamp)

    data, folder = get_report(project_id)

    if not data["timeline"]:
        raise ValueError("No indexed frames")

    if timestamp > data["duration_seconds"]:
        raise ValueError("Timestamp exceeds duration")

    entry = min(
        data["timeline"],
        key=lambda e: abs(
            e["observation_time"] - timestamp
        )
    )

    path = confined(entry["evidence_image"], folder)
    allowed = confined(folder / "frames", folder)

    if not path.is_relative_to(allowed):
        raise ValueError("Image outside project frames")

    if path.suffix.lower() not in (
        ".jpg", ".jpeg", ".png"
    ):
        raise ValueError("Unsupported image type")

    if not path.is_file():
        raise FileNotFoundError("Frame unavailable")

    return Image(path=str(path))

@mcp.tool()
def get_video_activity(
    project_id: str,
    limit: int = 5
) -> dict:
    """Find segments with high measured image activity."""

    data, _ = get_report(project_id)

    results = []

    for entry in data["timeline"]:
        motion = entry.get("measured_image_motion")

        if motion:
            results.append({
                "start": entry["start"],
                "end": entry["end"],
                "peak_motion_px": motion["peak_px"],
                "peak_residual_fraction": motion[
                    "peak_residual_fraction"
                ],
                "scene": entry["scene"]
            })

    results.sort(
        key=lambda e: e["peak_residual_fraction"],
        reverse=True
    )

    return {
        "segments": results[:max(1, min(limit, 20))],
        "limitations": [
            "Image activity is not necessarily object motion",
            "Intervals are not confirmed action boundaries"
        ]
    }


@mcp.tool()
def get_transcript(
    project_id: str,
    start: float = 0,
    end: float | None = None,
    limit: int = 30
) -> dict:
    """Retrieve timestamped local speech transcription."""

    data, folder = get_report(project_id)

    validate_time(start)

    if end is None:
        end = data["duration_seconds"]

    validate_time(end)

    if end < start:
        raise ValueError("Invalid time range")

    path = folder / "audio_evidence.json"

    if not path.exists():
        return {
            "status": "audio_not_processed",
            "segments": []
        }

    audio = load(path)

    matches = [
        {
            "start": s["start"],
            "end": s["end"],
            "text": s["text"],
            "avg_logprob": s.get("avg_logprob"),
            "evidence_type": "unverified_transcription"
        }
        for s in audio.get("segments", [])
        if s["end"] > start and s["start"] < end
    ]

    limit = max(1, min(limit, 100))

    return {
        "project_id": project_id,
        "status": audio["status"],
        "language": audio.get("language"),
        "start": start,
        "end": end,
        "segments": matches[:limit],
        "truncated": len(matches) > limit,
        "limitations": audio.get("limitations", [])
    }


@mcp.tool()
def search_audio(
    project_id: str,
    query: str,
    limit: int = 10
) -> dict:
    """Search locally transcribed speech by keywords."""

    data, folder = get_report(project_id)

    terms = set(re.findall(r"[a-z0-9]+", query.lower()))

    if not terms:
        raise ValueError("Empty query")

    path = folder / "audio_evidence.json"

    if not path.exists():
        return {
            "status": "audio_not_processed",
            "matches": []
        }

    audio = load(path)
    matches = []

    for segment in audio.get("segments", []):
        words = set(re.findall(
            r"[a-z0-9]+",
            segment["text"].lower()
        ))

        score = len(terms & words) / len(terms)

        if score > 0:
            matches.append({
                "start": segment["start"],
                "end": segment["end"],
                "text": segment["text"],
                "score": round(score, 3),
                "evidence_type": "unverified_transcription"
            })

    matches.sort(
        key=lambda x: (-x["score"], x["start"])
    )

    return {
        "query": query,
        "status": audio["status"],
        "matches": matches[:max(1, min(limit, 50))]
    }


@mcp.tool()
def get_analysis_status(project_id: str) -> dict:
    """Inspect persisted processing checkpoints."""

    validate_project_id(project_id)
    report = discover().get(project_id)
    if report:
        folder = report.parent
    else:
        folder = next((root / project_id for root in PROJECT_ROOTS
                       if root.resolve().is_relative_to(ROOT) and not (root / project_id).is_symlink() and (root / project_id / "pipeline_state.json").is_file()), None)
        if folder is None:
            raise ValueError("Unknown video project")

    state_path = folder / "pipeline_state.json"
    if not state_path.exists():
        return {"project_id": project_id, "status": "legacy_project",
                "coverage": load(report)["coverage"]}

    state = load(state_path)
    failures = [
        {"stage": name, "error_type": record.get("error_type"),
         "error": (record.get("error") or "No error detail recorded")[:500]}
        for name, record in state.get("stage_records", {}).items()
        if record.get("status") == "failed"
    ]
    progress = None
    if state.get("status") != "completed":
        try:
            data = load(folder / "semantic_progress.json")
            progress = {k: data[k] for k in ("status","total_samples","processed_samples","completed_observations","error_type","error") if k in data}
        except (OSError, ValueError, TypeError):
            pass
    return {
        "project_id": project_id,
        "semantic_progress": progress,
        "status": state.get("status"),
        "completed_stages": state.get(
            "completed_stages", []
        ),
        "timings_seconds": state.get(
            "timings_seconds", {}
        ),
        "coverage": load(report)["coverage"] if report else {},
        "failures": failures
    }


@mcp.tool()
def get_audio_quality(project_id: str) -> dict:
    """Inspect audio availability and silence detection."""

    data, folder = get_report(project_id)

    path = folder / "audio_evidence.json"

    if not path.exists():
        return {"status": "audio_not_processed"}

    audio = load(path)
    from src.audio.retries import windows
    repetitions = windows(audio.get("segments") or [])

    return {
        "repetition_candidates": [{"start": a, "end": b, "count": n} for a,b,n in repetitions[:5]],
        "repetition_candidate_count": len(repetitions),
        "repetition_note": "Unverified repeated text; genuine repetition is possible.",
        "project_id": project_id,
        "status": audio["status"],
        "backend": audio.get("backend"),
        "model": audio.get("model"),
        "device": audio.get("device"),
        "quality": audio.get("audio_quality"),
        "retry_count": len(audio.get("retry_review") or []),
        "retry_review": (audio.get("retry_review") or [])[:5],
        "segment_count": len(audio.get("segments", [])),
        "limitations": audio.get("limitations", [])
    }



import sys

sys.path.insert(0, str(ROOT / "src" / "analysis"))

def extract_frame(*args, **kwargs):
    from native_frames import extract_frame as implementation
    return implementation(*args, **kwargs)

def crop_frame(*args, **kwargs):
    from native_frames import crop_frame as implementation
    return implementation(*args, **kwargs)


@mcp.tool()
def search_ocr(
    project_id: str,
    query: str,
    limit: int = 20,
    min_confidence: float = 0.7
) -> dict:
    """Search timestamped native-resolution OCR evidence."""

    data, folder = get_report(project_id)
    path = folder / "ocr_evidence.json"

    query = query.strip().casefold()

    if not query:
        raise ValueError("Empty query")

    if not 0 <= min_confidence <= 1:
        raise ValueError("Invalid confidence threshold")

    if not path.exists():
        return {
            "status": "ocr_not_processed",
            "matches": []
        }

    report = load(path)
    matches = []

    for frame in report["observations"]:
        for entry in frame.get("detections", []):
            confidence = entry.get("confidence")

            if confidence is None:
                continue

            if confidence < min_confidence:
                continue

            if query in entry["text"].casefold():
                matches.append({
                    "timestamp": frame["timestamp"],
                    "text": entry["text"],
                    "confidence": confidence,
                    "normalized_box": entry.get(
                        "normalized_box"
                    ),
                    "evidence_type": "unverified_ocr"
                })

    matches.sort(
        key=lambda x: (
            -x["confidence"],
            x["timestamp"]
        )
    )

    limit = max(1, min(limit, 100))

    return {
        "status": "completed",
        "total_matches": len(matches),
        "matches": matches[:limit],
        "truncated": len(matches) > limit
    }


@mcp.tool()
def get_native_frame(
    project_id: str,
    timestamp: float
) -> Image:
    """Retrieve a native-resolution video frame."""

    data, folder = get_report(project_id)

    validate_time(timestamp)

    if timestamp >= data["duration_seconds"]:
        raise ValueError("Timestamp outside video")

    path = extract_frame(media_path(data["source"], folder), timestamp)

    return Image(path=str(path))


@mcp.tool()
def get_frame_region(
    project_id: str,
    timestamp: float,
    x: float,
    y: float,
    width: float,
    height: float,
    upscale: int = 1
) -> Image:
    """Retrieve a normalized region of a video frame."""

    data, folder = get_report(project_id)

    validate_time(timestamp)

    if timestamp >= data["duration_seconds"]:
        raise ValueError("Timestamp outside video")

    path = crop_frame(
        media_path(data["source"], folder),
        timestamp,
        x,
        y,
        width,
        height,
        upscale
    )

    return Image(path=str(path))


def evidence_page(project_id, filename):
    _, folder = get_report(project_id)
    state_path = folder / "pipeline_state.json"
    if state_path.exists():
        state = load(state_path)
        if state.get("schema_version") == 2 and state.get("status") != "completed":
            return None, "analysis_not_complete"
    path = folder / filename
    if not path.is_file():
        return None, "not_processed"
    return load(path), "completed"


@mcp.tool()
def get_text_changes(project_id: str, query: str = "", numeric_only: bool = False,
                     offset: int = 0, limit: int = 20) -> dict:
    """Page OCR changes matched by screen position. Candidates only, not verified edits."""
    data, status = evidence_page(project_id, "spatial_ocr.json")
    if data is None:
        return {"status": status, "matches": []}
    q = query.strip().casefold()
    matches = [e for e in data["events"]
               if (not numeric_only or e["kind"] == "numeric_change_candidate")
               and (not q or q in " ".join(str(e.get(k, "")) for k in ("before", "after", "label_candidate")).casefold())]
    offset = max(0, offset)
    limit = max(1, min(50, limit))
    return {"status": status, "matches": matches[offset:offset+limit],
            "total_matches": len(matches), "offset": offset,
            "truncated": offset+limit < len(matches), "limitations": data["limitations"]}


@mcp.tool()
def get_workflow_evidence(project_id: str, offset: int = 0, limit: int = 10) -> dict:
    """Page technical workflow evidence; use OCR and native frames to verify candidates."""
    data, status = evidence_page(project_id, "technical_evidence.json")
    if data is None:
        return {"status": status, "timeline": []}
    offset = max(0, offset)
    limit = max(1, min(30, limit))
    chunk = data["timeline"][offset:offset+limit]
    # Full transcripts and spatial changes remain accessible through dedicated tools.
    return {"status": status, "project_id": project_id, "duration_seconds": data["duration_seconds"],
            "coverage": data["coverage"], "audio_status": data["audio_status"],
            "recurring_ocr_candidates": data["recurring_ocr_candidates"][:30],
            "timeline": chunk, "offset": offset, "total_entries": len(data["timeline"]),
            "truncated": offset+limit < len(data["timeline"]),
            "limitations": data["limitations"]}


sys.path.insert(0,str(ROOT))
import knowledge_vi as knowledge

@mcp.tool()
def search_knowledge(query: str="", project_id: str="", offset: int=0, limit: int=15) -> dict:
    """Search candidate steps using action synonyms or page a workflow with an empty query."""
    return knowledge.library(query,project_id,offset,limit)

@mcp.tool()
def compare_samples(project_id: str, before: int, after: int) -> dict:
    """Compare two ordered sample indices. Pixel changes cannot establish causality."""
    _,folder=get_report(project_id)
    samples=load(folder/"visual_evidence.json")["sampled_frames"]
    if not 0<=before<after<len(samples):
        raise ValueError("Invalid sample pair")
    a,b=samples[before],samples[after]
    metrics=knowledge.compare(str(confined(a["image"],folder)),str(confined(b["image"],folder)))
    if not metrics: raise ValueError("Samples unavailable")
    return dict(times=[a["time"],b["time"]],**metrics)

@mcp.tool()
def integration_evidence(project_id: str, sample: int=0) -> dict:
    """Read-only evidence reference and optional external image workflow template. No job submission."""
    _,folder=get_report(project_id)
    samples=load(folder/"visual_evidence.json")["sampled_frames"]
    if not 0<=sample<len(samples): raise ValueError("Invalid sample")
    frame=samples[sample]
    ids=[]
    available=False  # External installation discovery disabled in public candidate.
    frame=dict(frame, image=str(confined(frame["image"],folder)))
    name=f"vi_{project_id}_{sample}.jpg"
    return dict(external_projects=ids[:50],evidence=dict(project_id=project_id,time=frame["time"],
                image=frame["image"],verified=False),required_input=name,
                comfy={"1":{"class_type":"LoadImage","inputs":{"image":name}},
                       "2":{"class_type":"PreviewImage","inputs":{"images":["1",0]}}} if available else None)


if __name__ == "__main__":
    mcp.run(transport="stdio")
