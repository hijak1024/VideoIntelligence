# v0.1.0 source release review

- Source inventory: 63 files after restoring .gitignore and the cross-platform CI workflow. Reviewed content of all originally staged files and reachable Git history; targeted scans found no known historical identifiers, personal paths, personal email addresses, or common credential signatures. No media, model weights or generated private evidence were identified. Commit author email privacy checked; GitHub noreply author addresses used.
- Maintainer reports independent AI-assisted source development without employer code and working local GPU inference.
- GitHub Actions on commit b304eb29ab5d0b80062a1a60148e6cdf78c58e6f passed on Windows and Linux (Python 3.11): 28 passed, 2 skipped, 6 subtests passed on each. MCP protocol integration passed. Two audio tests skipped on hosted runners without FFmpeg; prior local synthetic audio and video tests passed.
- Source-only upstream dependency license review documented in DEPENDENCY_REVIEW.md. No third-party distributions bundled. Exact-version and transitive licenses, model weight terms and source ownership beyond maintainer confirmation are not exhaustively certified.
- No claim of external adoption, real-world semantic accuracy or measured GPU savings. Synthetic benchmark measures frame selection only.
- Keep media, logs, credentials, private evidence and caches outside Git. Targeted scanning is not a guarantee of confidentiality.
- Maintainer approved public release under Apache-2.0. Application submissions require separate review of the requested details and terms. Apache-2.0 source license text included.

CI evidence: https://github.com/hijak1024/VideoIntelligence/actions/runs/52997533206
