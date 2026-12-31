# Source-only release: third-party dependency review

Reviewed 2026-12-31. This repository distributes project source and synthetic test generators, not third-party wheels, binaries, model weights or historical media. Dependencies are installed separately and retain their own terms. The following upstream license families were checked; this is not an exact-version, full transitive SBOM or legal opinion.

| Dependency | Upstream terms | Source |
|---|---|---|
| NumPy | BSD-3-Clause; separately licensed components | [License](https://github.com/numpy/numpy/blob/main/doc/source/license.rst) |
| opencv-python | MIT packaging scripts; Apache-2.0 OpenCV; bundled FFmpeg/Qt and other components have separate terms | [Packaging license details](https://pypi.org/project/opencv-python/) |
| Pillow | MIT-CMU | [License](https://github.com/python-pillow/Pillow/blob/main/LICENSE) |
| psutil | BSD-3-Clause | [License](https://github.com/giampaolo/psutil/blob/master/LICENSE) |
| MCP Python SDK | MIT | [Upstream](https://github.com/modelcontextprotocol/python-sdk/) |
| RapidOCR | Apache-2.0 | [Package metadata](https://pypi.org/project/rapidocr/) |
| ONNX Runtime | MIT | [License](https://github.com/microsoft/onnxruntime/blob/main/LICENSE) |
| OpenAI Whisper | MIT | [Package metadata](https://github.com/openai/whisper/blob/main/pyproject.toml) |
| PyTorch | BSD-style license, with additional component notices | [License](https://github.com/pytorch/pytorch/blob/main/LICENSE) |
| yt-dlp | Unlicense for upstream source; bundled distributions may differ | [License](https://github.com/yt-dlp/yt-dlp/blob/master/LICENSE) |
| nvidia-ml-py | BSD-style redistribution conditions | [Package metadata and license](https://pypi.org/project/nvidia-ml-py/) |

FFmpeg, Ollama, CUDA drivers and independently obtained model weights have separate licenses. Do not bundle these or other third-party artifacts without checking the exact versions, notices and redistribution terms. The requirements files are not locked, so the resolved dependency graph can change. Before a binary distribution is created, lock per-platform versions, generate a transitive SBOM, check every included artifact and preserve required notices.

No obvious incompatible bundled dependency was identified in the source-only inventory. This does not establish that every possible installation is cleared or that all project source has been independently cleared of third-party claims. The maintainer reports independent AI-assisted development with no employer code. Project source license: proposed Apache-2.0 pending owner publication approval.
