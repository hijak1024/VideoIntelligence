import re, subprocess, time

def windows(segments):
    runs=[]
    for s in segments:
        key=" ".join(re.findall(r"\w+",s["text"].casefold()))
        if not key:
            continue
        if runs and runs[-1][0]==key and s["start"]-runs[-1][2]<2:
            runs[-1][2]=s["end"]
            runs[-1][3]+=1
        else:
            runs.append([key,s["start"],s["end"],1])
    return [(max(0,a-1),min(a+24,b+1),n) for _,a,b,n in runs if n>=3]

def review(segments,source,model,language,device):
    import numpy as np
    out=[]
    for a,b,n in windows(segments)[:5]:
        t=time.perf_counter()
        try:
            data=subprocess.check_output(["ffmpeg","-nostdin","-v","error","-ss",str(a),
                "-i",str(source),"-t",str(b-a),"-map","0:a:0","-ac","1","-ar","16000",
                "-f","f32le","-"],timeout=60)
            if not data:
                raise ValueError("No audio decoded for retry")
            result=model.transcribe(np.frombuffer(data,dtype="<f4").copy(),language=language,
                condition_on_previous_text=False,temperature=0,fp16=device=="cuda",verbose=None)
            out.append(dict(start=a,end=a+len(data)/64000,repetitions=n,
                            candidate=result["text"],seconds=round(time.perf_counter()-t,3),status="candidate"))
        except Exception as exc:
            # An optional alternate must never destroy a successful original transcript.
            out.append(dict(start=a,end=b,repetitions=n,candidate="",status="retry_failed",
                            error_type=type(exc).__name__,error=str(exc)[:500] or type(exc).__name__,
                            seconds=round(time.perf_counter()-t,3)))
    return out
