import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import torch
import whisper
from audio_quality import inspect_audio

ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = ROOT / "models" / "whisper"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

def probe_audio(source):
    result = subprocess.run(
        [
            "ffprobe",
            "-v", "error",
            "-select_streams", "a",
            "-show_entries",
            "stream=index,codec_name,channels,sample_rate",
            "-of", "json",
            str(source)
        ],
        capture_output=True,
        text=True,
        check=True
    )

    return json.loads(result.stdout).get("streams", [])

def transcribe(source, output, model_name, language, vad=False):
    source = Path(source).resolve()
    output = Path(output).resolve()

    if not source.is_file():
        raise FileNotFoundError(source)

    output.parent.mkdir(parents=True, exist_ok=True)

    streams = probe_audio(source)

    if not streams:
        result = {
            "source": str(source),
            "status": "no_audio_stream",
            "segments": []
        }

        output.write_text(
            json.dumps(result, indent=2),
            encoding="utf-8"
        )

        print(json.dumps(result, indent=2))
        return

    quality = inspect_audio(source)

    print(json.dumps(quality, indent=2), flush=True)

    if quality["effectively_silent"]:
        report = {
            "schema_version": "0.2",
            "source": str(source),
            "status": "skipped_silent_audio",
            "backend": "ffmpeg_audio_quality",
            "audio_quality": quality,
            "audio_streams": streams,
            "text": "",
            "segments": [],
            "limitations": [
                "Amplitude-based silence detection",
                "Speech below the configured threshold may be missed"
            ]
        }

        output.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8"
        )

        print("Silent audio: transcription skipped.")
        return

    vad_report = {"status": "not_requested"}
    if vad:
        from voice_activity import detect
        vad_report = detect(source)
        if not vad_report["segments"]:
            report = {
                "source": str(source), "status": "skipped_no_probable_speech",
                "backend": "silero-vad", "audio_streams": streams,
                "audio_quality": quality, "vad": vad_report, "text": "", "segments": [],
                "limitations": ["VAD may miss quiet or unusual speech; run without --vad to override."]
            }
            output.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print("No probable speech detected by VAD.")
            return

    device = "cpu"
    free_gb = None

    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        free_gb = free / (1024 ** 3)

        if free_gb >= 8:
            device = "cuda"

    print(
        f"Model: {model_name} | Device: {device} "
        f"| Free VRAM: {free_gb}",
        flush=True
    )

    if device == "cpu" and model_name == "turbo" and (MODEL_DIR/"small.pt").exists():
        model_name = "small"
        print(
            "Using smaller CPU model due to GPU availability.",
            flush=True
        )

    started = time.perf_counter()

    from local_weights import resolve_weight
    weights = resolve_weight(MODEL_DIR, model_name, whisper._MODELS)
    # Passing a filesystem path prevents Whisper's named-model download path.
    model = whisper.load_model(str(weights), device=device)
    # Preserve the named model's word-timestamp alignment heads.
    heads = whisper._ALIGNMENT_HEADS.get(model_name)
    if heads is not None:
        model.set_alignment_heads(heads)

    result = model.transcribe(
        str(source),
        language=language,
        task="transcribe",
        word_timestamps=True,
        temperature=0,
        fp16=(device == "cuda"),
        verbose=False
    )

    segments = []

    for segment in result.get("segments", []):
        segments.append({
            "start": round(segment["start"], 3),
            "end": round(segment["end"], 3),
            "text": segment["text"].strip(),
            "avg_logprob": segment.get("avg_logprob"),
            "no_speech_prob": segment.get("no_speech_prob"),
            "words": [
                {
                    "start": round(word["start"], 3),
                    "end": round(word["end"], 3),
                    "word": word["word"],
                    "probability": word.get("probability")
                }
                for word in segment.get("words", [])
            ]
        })

    if vad_report["status"] == "evaluated":
        for segment in segments:
            segment["overlaps_probable_speech"] = any(
                v["end"] > segment["start"] and v["start"] < segment["end"]
                for v in vad_report["segments"]
            )

    from retries import review
    retry = review(segments, source, model, result.get("language"), device)
    report = {
        "retry_review": retry,
        "schema_version": "0.1",
        "source": str(source),
        "status": "completed",
        "backend": "openai-whisper-local",
        "model": model_name,
        "device": device,
        "language": result.get("language"),
        "audio_streams": streams,
        "audio_quality": quality,
        "vad": vad_report,
        "elapsed_seconds": round(
            time.perf_counter() - started, 2
        ),
        "text": result.get("text", "").strip(),
        "segments": segments,
        "limitations": [
            "Transcription may contain recognition errors",
            "Word timestamps are estimated",
            "Silence and background sounds may cause hallucinations",
            "Speaker identification is not implemented"
        ]
    }

    output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print(json.dumps({
        "status": report["status"],
        "model": model_name,
        "device": device,
        "language": report["language"],
        "segments": len(segments),
        "words": len(report["text"].split()),
        "elapsed_seconds": report["elapsed_seconds"],
        "output": str(output)
    }, indent=2))

    del model

    if device == "cuda":
        torch.cuda.empty_cache()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="turbo")
    parser.add_argument("--language", default=None)
    parser.add_argument("--vad", action="store_true")
    args = parser.parse_args()

    transcribe(
        args.source,
        args.output,
        args.model,
        args.language,
        args.vad
    )
