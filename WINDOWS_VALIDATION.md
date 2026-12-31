# Native validation (not yet executed on Windows)
Extract this archive to a new directory, not an existing installation. From PowerShell in that directory:

```powershell
py -3.11 -m venv .venv
$Py = "$PWD\.venv\Scripts\python.exe"
& $Py -m pip install -r requirements-full.txt pytest
& $Py -m pip check
& $Py -m pytest -q tests
& $Py scripts/generate_demo.py demo/synthetic.mp4
ollama list
& $Py analyze_video.py demo/synthetic.mp4 --interval 1
```

FFmpeg/ffprobe and Ollama must already be installed. The configured Qwen vision model and verified local Whisper turbo weights must be available. Do not download models without reviewing their licenses. The demo contains a tone, not speech; it cannot establish speech recognition accuracy. A passing run must produce visual, semantic, audio, fused and OCR evidence. Inspect failures before proceeding. Do not share raw logs or generated evidence without reviewing paths and identifiers. The MCP protocol test must pass, not skip. Keep the release private until dependency licenses and final manual review are cleared.
