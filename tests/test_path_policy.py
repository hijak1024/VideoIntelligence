import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/mcp_server'))
from path_policy import confined, media_path

def test_confined(tmp_path):
    assert confined('frames/a.png',tmp_path)==tmp_path/'frames/a.png'
    with pytest.raises(ValueError): confined('../outside',tmp_path)
    with pytest.raises(ValueError): confined(tmp_path.parent/'outside',tmp_path)
    with pytest.raises(ValueError): media_path('secret.txt',tmp_path)
    assert media_path('video.mp4',tmp_path)==tmp_path/'video.mp4'

def test_symlink(tmp_path):
    root=tmp_path/'project';root.mkdir()
    try: (root/'link').symlink_to(tmp_path,target_is_directory=True)
    except OSError: pytest.skip('symlink unavailable')
    with pytest.raises(ValueError): confined('link/secret.mp4',root)
