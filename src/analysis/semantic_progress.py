"""Durable ordered sample ledger; commits completed samples, never publishes partial reports."""
import contextlib
import hashlib
import json
import os
import sqlite3
import tempfile
from pathlib import Path

def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def atomic_json(path,value):
    path=Path(path)
    fd,tmp=tempfile.mkstemp(prefix=path.name+".",suffix=".tmp",dir=path.parent)
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as f:
            json.dump(value,f,ensure_ascii=True,indent=2)
            f.flush(); os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

def signature(report,code,options):
    return hashlib.sha256(json.dumps([digest(report),[digest(p) for p in code],options],sort_keys=True).encode()).hexdigest()

@contextlib.contextmanager
def ledger(project,key):
    path=Path(project)/("semantic_resume_"+key+".sqlite3")
    with contextlib.closing(sqlite3.connect(path,timeout=30)) as db:
        db.execute("PRAGMA synchronous=FULL")
        db.execute("CREATE TABLE IF NOT EXISTS samples(i INTEGER PRIMARY KEY, image_hash TEXT NOT NULL, record TEXT NOT NULL)")
        db.commit()
        yield db

def progress(project,key,total,processed,observations,status,error=None):
    out=dict(schema_version=1,signature=key,total_samples=total,processed_samples=processed,
             completed_observations=observations,status=status)
    if error:
        out["error_type"]=type(error).__name__
        out["error"]=str(error).strip()[:500] or type(error).__name__
    atomic_json(Path(project)/"semantic_progress.json",out)

def decide(i,samples,delta,last_time,threshold,max_gap,adaptive=False):
    s=samples[i]
    # Stable intervals can stretch only to the explicitly configured max gap.
    # Moderate changes have a shorter deadline; scene markers always win.
    gap=max_gap
    if adaptive and delta>=threshold/2:gap=max_gap/2
    tail=(i==len(samples)-1 and (adaptive or delta>=threshold/2))
    return not tail and delta<threshold and s["time"]-last_time<gap and not s["scene_change_candidate"]

def run_samples(evidence,project,key,fingerprint,difference,describe,threshold,max_gap,adaptive=False):
    samples=evidence["sampled_frames"]
    observations=[]; skipped=0; reused=0; cache_hits=0
    previous=None; last_time=-10000; processed=0
    if not samples: raise ValueError("No sampled frames")
    progress(project,key,len(samples),0,0,"running")
    try:
        with ledger(project,key) as db:
            for i,s in enumerate(samples):
                timestamp=s["time"]; path=Path(s["image"])
                image_hash=digest(path)
                current=fingerprint(path)
                delta=difference(current,previous) if previous is not None else 255.0
                skip=decide(i,samples,delta,last_time,threshold,max_gap,adaptive)
                saved=db.execute("SELECT image_hash,record FROM samples WHERE i=?",(i,)).fetchone()
                if saved:
                    if saved[0]!=image_hash: raise ValueError(f"Resume image changed at sample {i}; preserve ledger and investigate")
                    item=json.loads(saved[1])
                    if (item is None)!=skip: raise ValueError(f"Resume sampling decision mismatch at sample {i}")
                    reused+=1
                else:
                    item=None if skip else describe(s,path,delta)
                    with db:
                        db.execute("INSERT INTO samples VALUES(?,?,?)",(i,image_hash,json.dumps(item,ensure_ascii=True)))
                if skip:
                    skipped+=1
                else:
                    if not isinstance(item,dict) or item.get("status")!="ok":
                        raise ValueError(f"Invalid resume observation at sample {i}")
                    observations.append(item)
                    cache_hits+=int(bool(item.get("cached")))
                    previous=current; last_time=timestamp
                processed=i+1
                if processed%25==0 or processed==len(samples):
                    progress(project,key,len(samples),processed,len(observations),"running")
        if not observations: raise ValueError("No semantic observations")
        progress(project,key,len(samples),processed,len(observations),"samples_complete")
        return observations,skipped,cache_hits,reused
    except BaseException as exc:
        status="paused" if type(exc).__name__=="InferencePaused" else "failed"
        progress(project,key,len(samples),processed,len(observations),status,exc)
        raise
