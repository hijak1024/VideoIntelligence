import subprocess
import re

def inspect_audio(source):
    result = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostdin",
            "-i", str(source),
            "-map", "0:a:0",
            "-vn",
            "-af",
            "silencedetect=noise=-40dB:d=0.5,volumedetect",
            "-f", "null", "-"
        ],
        capture_output=True,
        text=True,
        errors="replace"
    )

    if result.returncode != 0:
        raise RuntimeError(
            "FFmpeg audio inspection failed:\n"
            + result.stderr[-2000:]
        )

    output = result.stderr

    duration_match = re.search(
        r"Duration:\s*(\d+):(\d+):([\d.]+)",
        output
    )

    duration = None

    if duration_match:
        h, m, s = map(float, duration_match.groups())
        duration = h * 3600 + m * 60 + s

    silences = [
        float(v) for v in re.findall(
            r"silence_duration:\s*([\d.]+)",
            output
        )
    ]

    peak = re.search(
        r"max_volume:\s*(-?[\d.]+)\s*dB",
        output
    )

    mean = re.search(
        r"mean_volume:\s*(-?[\d.]+)\s*dB",
        output
    )

    silent_seconds = sum(silences)

    fraction = (
        min(1.0, silent_seconds / duration)
        if duration and duration > 0
        else None
    )

    peak_db = float(peak.group(1)) if peak else None

    effectively_silent = (
        fraction is not None
        and fraction >= 0.995
        and peak_db is not None
        and peak_db <= -40
    )

    return {
        "duration_seconds": duration,
        "silent_seconds": round(silent_seconds, 3),
        "silence_fraction": fraction,
        "peak_db": peak_db,
        "mean_db": float(mean.group(1)) if mean else None,
        "effectively_silent": effectively_silent,
        "speech_detection": "not_evaluated",
        "method": "ffmpeg_amplitude_analysis"
    }
