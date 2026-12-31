import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent

PYTHON = Path(sys.executable)
AUDIO_PYTHON = Path(os.environ.get("VI_AUDIO_PYTHON", sys.executable))

DOWNLOADS = ROOT / "cache/downloads"


def load(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )

def save(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )
    temp.replace(path)

def run_stage(name, command, env=None, log_dir=None):
    from stage_runner import run_logged
    return run_logged(name,command,env,log_dir or ROOT/"logs"/"stages")

def acquire(source):
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    parsed = urlparse(source)

    if parsed.scheme in ("http", "https"):
        allowed = {
            "youtube.com",
            "www.youtube.com",
            "m.youtube.com",
            "youtu.be"
        }

        if parsed.hostname not in allowed:
            raise ValueError(
                "Only YouTube URLs are currently supported"
            )

        key = hashlib.sha256(
            source.encode()
        ).hexdigest()[:16]

        folder = DOWNLOADS / key
        folder.mkdir(exist_ok=True)

        manifest = folder / "source.json"

        if manifest.exists():
            existing = Path(load(manifest)["path"])
            if existing.is_file():
                print("Using cached video")
                return existing

        run_stage(
            "YouTube acquisition",
            [
                PYTHON, "-m", "yt_dlp",
                "--ignore-config", "--no-playlist",
                "--no-overwrites",
                "--restrict-filenames",
                "--merge-output-format", "mp4",
                "-f",
                "bv*[height<=1080]+ba/b[height<=1080]",
                "-o", str(folder / "%(id)s.%(ext)s"),
                "--", source
            ]
        )

        files = [
            p for p in folder.iterdir()
            if p.suffix.lower() in (
                ".mp4", ".mkv", ".webm"
            )
        ]

        if len(files) != 1:
            raise RuntimeError(
                "Unable to identify downloaded video"
            )

        save(manifest, {
            "url": source,
            "path": str(files[0].resolve())
        })

        return files[0].resolve()

    path = Path(source).expanduser().resolve()

    if not path.is_file():
        raise FileNotFoundError(path)

    return path

def integrate_audio(project):
    fused_path = project / "fused_evidence.json"
    audio_path = project / "audio_evidence.json"

    fused = load(fused_path)
    audio = load(audio_path)

    if Path(audio["source"]).resolve() != Path(
        fused["source"]
    ).resolve():
        raise ValueError("Audio and video sources differ")

    segments = audio.get("segments", [])

    fused["audio"] = {
        "status": audio["status"],
        "language": audio.get("language"),
        "backend": audio.get("backend"),
        "segment_count": len(segments),
        "quality": audio.get("audio_quality"),
        "vad": audio.get("vad"),
        "segments": [
            {
                "start": s["start"],
                "end": s["end"],
                "text": s["text"],
                "evidence_type": "unverified_transcription"
            }
            for s in segments
        ]
    }

    fused["coverage"]["audio_available"] = (
        audio["status"] != "no_audio_stream"
    )

    fused["coverage"]["audio_processed"] = True

    for entry in fused["timeline"]:
        entry["audio_segments"] = [
            {
                "start": s["start"],
                "end": s["end"],
                "text": s["text"]
            }
            for s in segments
            if s["end"] > entry["start"]
            and s["start"] < entry["end"]
        ]

    fused["limitations"] = [
        x for x in fused["limitations"]
        if x != "Audio has not been integrated"
    ]

    fused["limitations"].extend([
        "Speech recognition may contain errors",
        "Temporal overlap does not establish causation",
        "Audio and visual claims require verification"
    ])

    fused["schema_version"] = "0.4"

    save(fused_path, fused)

    (project / "compact_context.json").write_text(
        json.dumps(
            fused,
            separators=(",", ":"),
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

def analyze(source, interval, force, vad=False, ocr_detail=0):
    from pipeline_checkpoint import (Checkpoint, project_for, project_lock,
                                     valid_report, source_fingerprint)
    video = acquire(source)
    fingerprint = source_fingerprint(video, interval)
    project = project_for(ROOT, video)
    project.mkdir(parents=True, exist_ok=True)
    scripts = ROOT / "src/analysis"
    audio = ROOT / "src/audio"
    names = {n: project / (n + "_evidence.json") for n in ("visual","semantic","audio","fused","ocr")}
    env = os.environ.copy()
    env["VI_PROJECT_DIR"] = str(project)
    audio_env = os.environ.copy()
    print(f"Source: {video}\nProject: {project}", flush=True)
    with project_lock(project):
        cp = Checkpoint(project, fingerprint, force)
        from resources_vi import lease
        profiles={}
        def stage(name, outputs, command, files, dependencies=(), options=None, env=None, finish=None, legacy=True):
            def work():
                from contextlib import nullcontext
                start=time.perf_counter()
                with (lease() if name in ("semantic","audio") else nullcontext()) as info:
                    wait=time.perf_counter()-start
                    elapsed = run_stage(name, command, env, project/"logs")
                profiles[name]=dict(admission_seconds=round(wait,4),resources=info,process_seconds=elapsed)
                if finish:
                    finish(project)
                return round(time.perf_counter()-start,4)
            def validate():
                return valid_report(name, project, video, ocr_detail)
            tick=time.perf_counter()
            cp.run(name, outputs, work, validate, files, dependencies, options or {}, legacy)
            profiles.setdefault(name,{})["wall_seconds"]=round(time.perf_counter()-tick,4)
        stage("visual",[names["visual"]],[PYTHON,"-B",scripts/"video_analyzer.py",video,"--interval",interval],
              [scripts/"video_analyzer.py",scripts/"decode_probe.py"], env=env)
        stage("semantic",[names["semantic"]],[PYTHON,"-B",scripts/"semantic_analyzer.py",names["visual"],"--threshold",3,"--max-gap",5],
              [scripts/"semantic_analyzer.py", scripts/"semantic_backend.py", scripts/"semantic_progress.py", scripts/"ollama_local.py"],[names["visual"]])
        stage("audio",[names["audio"]],[AUDIO_PYTHON,"-B",audio/"transcribe.py",video,"--output",names["audio"],"--model","turbo"]+(["--vad"] if vad else []),
              [audio/"transcribe.py",audio/"audio_quality.py",audio/"voice_activity.py",audio/"retries.py",audio/"local_weights.py"], options={"vad":vad,"model":"turbo"},env=audio_env,legacy=not vad)
        # Rebuild fusion once, then reuse when all inputs and outputs match.
        stage("fusion",[names["fused"],project/"compact_context.json"],[PYTHON,"-B",scripts/"evidence_fusion.py",project],
              [scripts/"evidence_fusion.py",Path(__file__)],[names["visual"],names["semantic"],names["audio"]],finish=integrate_audio,legacy=False)
        stage("ocr",[names["ocr"]],[PYTHON,"-B",scripts/"ocr_analyzer.py",project,"--detail",ocr_detail],
              [scripts/"ocr_analyzer.py",scripts/"native_frames.py",ROOT/"sampling.py",ROOT/"resources_vi.py"],[names["fused"],names["visual"]], options={"detail":ocr_detail},legacy=not ocr_detail)
        stage("temporal_ocr",[project/"temporal_ocr.json"],[PYTHON,"-B",scripts/"temporal_ocr.py",project],
              [scripts/"temporal_ocr.py"],[names["ocr"]],legacy=False)
        stage("spatial_ocr",[project/"spatial_ocr.json"],[PYTHON,"-B",scripts/"spatial_ocr.py",project],
              [scripts/"spatial_ocr.py"],[names["ocr"]],legacy=False)
        stage("knowledge",[project/"technical_evidence.json"],[PYTHON,"-B",scripts/"technical_evidence.py",project],
              [scripts/"technical_evidence.py"],[names["fused"],names["ocr"],project/"spatial_ocr.json",project/"temporal_ocr.json"],legacy=False)
        if source_fingerprint(video, interval) != fingerprint:
            raise RuntimeError("Source changed during analysis; retry")
        cp.complete()
        if project.parent in (ROOT/"projects",ROOT/"src/projects"):
            from knowledge_vi import index
            tick=time.perf_counter()
            indexed=index(project)
            profiles["library"]=dict(result=indexed,wall_seconds=round(time.perf_counter()-tick,4))
        report={"profiles":profiles,"status":"completed","project_id":project.name,"project":str(project),
                "stage_decisions":cp.decisions,"timings_seconds":cp.timings,
                "context_bytes":(project/"compact_context.json").stat().st_size,
                "technical_context_bytes":(project/"technical_evidence.json").stat().st_size}
        save(project/"last_run.json",report)
        print(json.dumps(report,indent=2))

if __name__ == "__main__":
    import math
    parser=argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("--interval",type=float,default=1.0)
    parser.add_argument("--force",action="store_true",help="Recompute stages; per-image inference caches remain reusable")
    parser.add_argument("--vad",action="store_true",help="Optional local Silero voice activity detection")
    parser.add_argument("--ocr-detail",type=int,default=0,help="Extra OCR samples around image motion, 0-50")
    args=parser.parse_args()
    if not math.isfinite(args.interval) or args.interval<=0: parser.error("Interval must be finite and positive")
    if not 0<=args.ocr_detail<=50: parser.error("OCR detail must be 0-50")
    analyze(args.source,args.interval,args.force,args.vad,args.ocr_detail)
