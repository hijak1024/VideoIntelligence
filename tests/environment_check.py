import importlib
import json
import shutil
import sys
import urllib.request

modules = [
    "cv2", "scenedetect", "faster_whisper",
    "ctranslate2", "PIL", "numpy", "requests",
    "httpx", "pydantic", "mcp", "fastapi",
    "uvicorn", "psutil", "pynvml", "rich", "yt_dlp"
]

results = {
    "python": sys.version,
    "modules": {},
    "executables": {},
    "ollama": {},
    "gpu": {}
}

for name in modules:
    try:
        mod = importlib.import_module(name)
        results["modules"][name] = {
            "status": "OK",
            "version": str(getattr(mod, "__version__", "unknown"))
        }
    except Exception as exc:
        results["modules"][name] = {
            "status": "FAILED",
            "error": str(exc)
        }

for name in ["ffmpeg", "ffprobe", "ollama", "git"]:
    results["executables"][name] = shutil.which(name)

try:
    with urllib.request.urlopen(
        "http://127.0.0.1:11434/api/tags", timeout=10
    ) as response:
        data = json.load(response)
        results["ollama"] = {
            "status": "OK",
            "models": [
                model["name"] for model in data.get("models", [])
            ]
        }
except Exception as exc:
    results["ollama"] = {
        "status": "FAILED",
        "error": str(exc)
    }

try:
    import pynvml
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
    results["gpu"] = {
        "total_mib": round(memory.total / 1048576),
        "used_mib": round(memory.used / 1048576),
        "free_mib": round(memory.free / 1048576)
    }
    pynvml.nvmlShutdown()
except Exception as exc:
    results["gpu"] = {"error": str(exc)}

try:
    import ctranslate2
    results["whisper_cuda_devices"] = (
        ctranslate2.get_cuda_device_count()
    )
except Exception as exc:
    results["whisper_cuda_error"] = str(exc)

print(json.dumps(results, indent=2))

failed = any(
    item["status"] != "OK"
    for item in results["modules"].values()
)

sys.exit(1 if failed else 0)
