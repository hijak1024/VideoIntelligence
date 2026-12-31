"""Optional CPU Silero VAD. Audio samples are decoded locally by Whisper/FFmpeg."""
import importlib.metadata

def detect(source):
    import torch
    import whisper
    from silero_vad import load_silero_vad, get_speech_timestamps
    samples=whisper.load_audio(str(source))
    model=load_silero_vad()
    with torch.inference_mode():
        spans=get_speech_timestamps(torch.from_numpy(samples),model,sampling_rate=16000,return_seconds=False)
    return {"backend":"silero-vad","version":importlib.metadata.version("silero-vad"),"status":"evaluated",
            "segments":[{"start":round(s["start"]/16000,3),"end":round(s["end"]/16000,3)} for s in spans],
            "limitations":["Probable speech only; quiet or unusual speech may be missed."]}
