# VideoIntelligence

Local-first video analysis and structured evidence for AI agents. Supports adaptive frame selection, resumable semantic analysis, audio transcription, OCR and MCP evidence access.

## Quickstart

Use Python 3.11 in an isolated virtual environment and install FFmpeg separately.

```sh
python -m pip install -r requirements-core.txt pytest
python -m pytest -q tests
python analyze_video.py --help
```

Full inference requires `requirements-full.txt`, local Ollama and compatible model weights. Review their separate licenses before installation or redistribution. Generate original test footage using `python scripts/generate_demo.py --help`.

## Validation

29 core tests and 6 subtests passed in the Linux review environment; one MCP test was skipped. MCP and GPU inference are maintainer-confirmed, not independently reproduced for this exact package. Synthetic sampling results in `SYNTHETIC_BENCHMARK.json` measure frame selection, not real-world accuracy or GPU savings. CI configuration is included but not yet run remotely.

## Privacy and security

Keep the service local. Only analyze media you have permission to use. Never commit media, generated evidence, credentials or logs. Native MCP frame requests are confined to project directories. See SECURITY.md.

## License

Apache-2.0 for project source, subject to maintainer approval before public release. Third-party dependencies and model weights are separately licensed. No media, model weights or third-party binaries are bundled.
