"""Sequential semantic sampling with durable resume and a single final report write."""
import argparse
import json
import time
from pathlib import Path
import semantic_backend as backend
from semantic_backend import describe, MODEL, InferencePaused
from semantic_progress import atomic_json, signature, run_samples, decide

def fingerprint(path):
    import cv2
    import numpy as np
    image=cv2.imread(str(path))
    if image is None: raise RuntimeError(f"Unreadable sampled image: {path}")
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray,(64,64)).astype(np.float32)

def adaptive_fingerprint(path):
    from PIL import Image,ImageOps
    import numpy as np
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB").resize((64,64),Image.Resampling.BILINEAR),dtype=np.float32)

def adaptive_difference(current,previous):
    import numpy as np
    delta=np.abs(current-previous)
    # A local changed region (e.g. UI labels) can matter even with a static background.
    tiles=delta.reshape(8,8,8,8,3).mean(axis=(1,3,4))
    return max(float(delta.mean()),float(tiles.max())/2)

def difference(current,previous):
    import numpy as np
    return float(np.mean(np.abs(current-previous)))

def describe_sample(sample,path,delta):
    print(f"Analyzing {sample['time']:.2f}s (change={delta:.2f})",flush=True)
    tick=time.perf_counter()
    description,cached=describe(path)
    return dict(time=sample["time"],frame=sample["frame"],image=str(path),status="ok",
                visual_change=round(delta,3),describe_seconds=round(time.perf_counter()-tick,5),
                cached=cached,description=description)

def plan(evidence,threshold,max_gap,adaptive):
    previous=None; last_time=-10000; rows=[]
    fp,dist=(adaptive_fingerprint,adaptive_difference) if adaptive else (fingerprint,difference)
    samples=evidence["sampled_frames"]
    for i,s in enumerate(samples):
        path=Path(s["image"]); current=fp(path)
        delta=dist(current,previous) if previous is not None else 255.
        if decide(i,samples,delta,last_time,threshold,max_gap,adaptive):continue
        cached=backend.cached_description(path)
        rows.append(dict(index=i,frame=s["frame"],time=s["time"],cached=cached is not None,
                         provenance=cached.get("_cache_provenance") if cached else None))
        previous=current;last_time=s["time"]
    return dict(total=len(samples),selected=len(rows),cached=sum(r["cached"] for r in rows),
                estimated_uncached=sum(not r["cached"] for r in rows),selection=rows,
                note="CPU-only estimate; does not account for resumed ledger entries or later cache changes.")

def analyze(report_path,threshold,max_gap,adaptive=False,max_calls=None,cache_only=False,plan_only=False):
    report_path=Path(report_path)
    evidence=json.loads(report_path.read_text(encoding="utf-8-sig"))
    backend.SESSION=backend.Session(max_calls,cache_only)
    if plan_only:
        result=plan(evidence,threshold,max_gap,adaptive)
        atomic_json(report_path.parent/"semantic_plan.json",result)
        print(json.dumps({k:v for k,v in result.items() if k!="selection"},indent=2),flush=True)
        return
    code=[Path(__file__).with_name("ollama_local.py"),Path(__file__),Path(__file__).with_name("semantic_backend.py"),Path(__file__).with_name("semantic_progress.py")]
    key=signature(report_path,code,dict(model=MODEL,threshold=threshold,max_gap=max_gap,adaptive=adaptive))
    started=time.perf_counter()
    fp,dist=(adaptive_fingerprint,adaptive_difference) if adaptive else (fingerprint,difference)
    try:
        observations,skipped,hits,resumed=run_samples(evidence,report_path.parent,key,fp,dist,describe_sample,threshold,max_gap,adaptive=adaptive)
    except InferencePaused:
        print(json.dumps(dict(status="paused",new_requests=backend.SESSION.calls,progress=str(report_path.parent/"semantic_progress.json"))),flush=True)
        return
    result=dict(schema_version="0.2",source=evidence["source"],project_id=evidence["project_id"],
                model=MODEL,total_sampled_frames=len(evidence["sampled_frames"]),
                skipped_similar_frames=skipped,cache_hits=hits,failures=0,observations=observations,
                resumed_samples=resumed,new_requests_this_run=backend.SESSION.calls,adaptive_sampling=adaptive,elapsed_seconds=round(time.perf_counter()-started,2))
    destination=report_path.parent/"semantic_evidence.json"
    atomic_json(destination,result)
    print(json.dumps(dict(report=str(destination),successful_descriptions=len(observations),
                          skipped=skipped,failures=0,cache_hits=hits,resumed_samples=resumed,
                          elapsed_seconds=result["elapsed_seconds"]),indent=2),flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("report")
    parser.add_argument("--threshold",type=float,default=3.0)
    parser.add_argument("--max-gap",type=float,default=5.0)
    parser.add_argument("--adaptive",action="store_true")
    parser.add_argument("--max-calls",type=int)
    parser.add_argument("--cache-only",action="store_true")
    parser.add_argument("--plan-only",action="store_true")
    args=parser.parse_args()
    if args.threshold<=0 or args.max_gap<=0 or (args.max_calls is not None and args.max_calls<0):parser.error("Invalid sampling or budget")
    analyze(args.report,args.threshold,args.max_gap,args.adaptive,args.max_calls,args.cache_only,args.plan_only)
