import cv2, time, hashlib

def choose(video):
    # Compare FFmpeg thread budgets on identical decoded pixels.
    timings={}
    reference=None
    for n in (0,2,4):
        cap=None
        try:
            t=time.perf_counter()
            cap=cv2.VideoCapture(str(video),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,n])
            digest=hashlib.sha256()
            count=0
            for _ in range(24):
                ok,image=cap.read()
                if not ok: break
                digest.update(image)
                count+=1
            if count:
                key=(count,digest.digest())
                if n==0: reference=key
                if reference==key: timings[n]=round(time.perf_counter()-t,5)
        except (cv2.error,AttributeError):
            pass
        finally:
            if cap is not None: cap.release()
    best=min(timings,key=timings.get) if timings else 0
    cap=cv2.VideoCapture(str(video),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,best]) if best else cv2.VideoCapture(str(video))
    if not cap.isOpened():
        cap=cv2.VideoCapture(str(video))
        best=0
    return cap,dict(ffmpeg_threads=best,probe_seconds=timings)
