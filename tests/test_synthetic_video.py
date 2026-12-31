"""Original synthetic fixture; no external footage or model calls."""
import json, os, subprocess, sys, tempfile
from pathlib import Path
import cv2
import numpy as np
ROOT = Path(__file__).resolve().parents[1]

def test_decode_synthetic():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        video = root / 'synthetic.avi'
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 10, (320,240))
        assert writer.isOpened()
        try:
            for i in range(60):
                frame = np.full((240,320,3), 25 if i < 30 else 180, np.uint8)
                cv2.rectangle(frame,(i*3,70),(i*3+40,110),(0,220,40),-1)
                writer.write(frame)
        finally:
            writer.release()
        output = root / 'evidence'
        subprocess.run([sys.executable,str(ROOT/'src/analysis/video_analyzer.py'),str(video),'--interval','0.5'],env={**os.environ,'VI_PROJECT_DIR':str(output)},check=True,capture_output=True)
        report = json.loads((output/'visual_evidence.json').read_text())
        assert report['frames_processed']==60
        assert abs(report['duration_estimate']-6)<0.01
        assert len(report['sampled_frames'])>=12
        assert all(Path(s['image']).is_file() for s in report['sampled_frames'])
