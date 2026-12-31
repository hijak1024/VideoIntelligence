"""Generate original synthetic footage with an audio tone; no external assets."""
import argparse, subprocess, tempfile
from pathlib import Path
import cv2
import numpy as np

def generate(output):
    output = Path(output).resolve()
    if output.exists(): raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp)/"demo.avi"
        writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320,240))
        if not writer.isOpened(): raise RuntimeError("Video writer unavailable")
        try:
            for i in range(60):
                frame = np.full((240,320,3),25 if i<30 else 180,np.uint8)
                cv2.rectangle(frame,(i*3,70),(i*3+40,110),(0,220,40),-1)
                cv2.putText(frame,"DEMO A" if i<30 else "DEMO B",(15,35),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)
                writer.write(frame)
        finally: writer.release()
        subprocess.run(["ffmpeg","-v","error","-n","-i",str(raw),"-f","lavfi","-i","sine=frequency=440:sample_rate=16000","-t","6","-c:v","mpeg4","-c:a","aac",str(output)],check=True)
    return output

if __name__ == "__main__":
    p=argparse.ArgumentParser(); p.add_argument("output"); print(generate(p.parse_args().output))
