"""Resolve existing Whisper weights without downloading; refuse mismatched content."""
import hashlib
from pathlib import Path
from urllib.parse import urlparse

def resolve_weight(directory,name,registry):
    if name not in registry: raise ValueError(f"Unknown installed Whisper model name: {name}")
    url=urlparse(registry[name]); parts=url.path.split("/")
    path=Path(directory)/parts[-1]
    if not path.is_file(): raise FileNotFoundError(f"Local Whisper weight missing: {path}; downloads disabled")
    expected=parts[-2]
    if len(expected)!=64 or any(c not in "0123456789abcdef" for c in expected):
        raise ValueError("Whisper registry lacks expected SHA-256")
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    if h.hexdigest()!=expected: raise ValueError(f"Local Whisper weight hash mismatch: {path}; preserved")
    return path
