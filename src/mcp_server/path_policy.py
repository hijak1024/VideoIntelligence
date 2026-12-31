"""Fail closed on manifest paths outside an explicitly allowed directory."""
from pathlib import Path

def confined(path, root):
    root = Path(root).resolve()
    path = Path(path)
    if not path.is_absolute():
        path = root / path
    path = path.resolve()
    if not path.is_relative_to(root):
        raise ValueError('Path outside authorized directory')
    return path

def media_path(path, project):
    path = confined(path, project)
    if path.suffix.lower() not in {'.mp4','.avi','.mov','.mkv','.webm','.m4v'}:
        raise ValueError('Unsupported video type')
    return path
