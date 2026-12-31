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

GitHub Actions passed on Windows and Linux with Python 3.11: 28 tests and 6 subtests passed on each, including MCP protocol integration. Two audio tests were skipped on the hosted runners without FFmpeg; the earlier local synthetic audio tests passed. Local GPU inference is maintainer-confirmed, not independently reproduced on GitHub. Synthetic sampling results in `SYNTHETIC_BENCHMARK.json` measure frame selection, not real-world accuracy or GPU savings. See the [CI results](https://github.com/hijak1024/VideoIntelligence/actions/runs/52997533206).

## Privacy and security

Keep the service local. Only analyze media you have permission to use. Never commit media, generated evidence, credentials or logs. Native MCP frame requests are confined to project directories. See SECURITY.md.

## License

Apache-2.0 for project source, subject to maintainer approval before public release. Third-party dependencies and model weights are separately licensed. No media, model weights or third-party binaries are bundled.
