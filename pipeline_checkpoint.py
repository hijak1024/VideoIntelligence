"""Stage cache with atomic checkpoint files and project-level writer lock."""
import contextlib
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

def load(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

def save(p,data):
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding="utf-8")
    tmp.replace(p)

def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def source_fingerprint(video,interval):
    stat=video.stat()
    return {"size":stat.st_size,"mtime_ns":stat.st_mtime_ns,"interval":interval}

def project_for(root,video):
    stat=video.stat()
    key=hashlib.sha256(str(video).encode()+str(stat.st_mtime_ns).encode()+str(stat.st_size).encode()).hexdigest()[:16]
    canonical=root/"projects"/key
    legacy=root/"src/projects"/key
    if canonical.exists() and legacy.exists():
        raise RuntimeError(f"Ambiguous project ID: {key}")
    return legacy if legacy.exists() else canonical

@contextlib.contextmanager
def project_lock(project):
    p=project/".pipeline.lock"
    with p.open("a+b") as f:
        f.seek(0,2)
        if f.tell()==0:
            f.write(b"0"); f.flush()
        f.seek(0)
        if os.name=="nt":
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try: yield
        finally:
            f.seek(0)
            if os.name=="nt": msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
            else: fcntl.flock(f,fcntl.LOCK_UN)

class Checkpoint:
    def __init__(self,project,fingerprint,force=False):
        self.path=project/"pipeline_state.json"
        self.fingerprint=fingerprint
        self.force=force
        old=load(self.path) if self.path.exists() else {}
        same=old.get("fingerprint")==fingerprint
        self.legacy=set(old.get("completed_stages",[])) if same and "stage_records" not in old else set()
        self.records=old.get("stage_records",{}) if same else {}
        self.state={"schema_version":2,"fingerprint":fingerprint,"stage_records":self.records,
                    "completed_stages":[],"status":"in_progress"}
        self.decisions={}; self.timings={}; self.changed=set()
        self._save()
    def _save(self):
        self.state["completed_stages"]=[n for n,v in self.records.items() if v.get("status")=="completed"]
        save(self.path,self.state)
    def run(self,name,outputs,work,validate,files=(),dependencies=(),options=None,legacy=True):
        signature={"code":{str(p):digest(p) for p in files},"inputs":{str(p):digest(p) for p in dependencies},"options":options or {}}
        old=self.records.get(name,{})
        def hashes(): return {p.name:digest(p) for p in outputs}
        can_read=all(p.is_file() for p in outputs)
        if not self.force and can_read and validate():
            if old.get("status")=="completed" and old.get("signature")==signature and old.get("outputs")==hashes():
                self.decisions[name]="reused"; return
            # OCR was historically run separately; validate source and sample timestamps.
            if legacy and self.legacy and (name in self.legacy or name=="ocr") and not (name in {"semantic","ocr"} and self.changed.intersection({"visual","semantic"})):
                self.records[name]={"status":"completed","signature":signature,"outputs":hashes(),"adopted":True}
                self.decisions[name]="adopted"; self._save(); return
        self.records[name]={"status":"running","signature":signature}
        self._save()
        # Reports are restored if a subprocess fails, but old records are not trusted.
        # Per-frame caches are safe to retain and speed retries.
        with tempfile.TemporaryDirectory(prefix=".stage-",dir=self.path.parent) as temp:
            backups={}
            for p in outputs:
                if p.is_file():
                    b=Path(temp)/p.name; shutil.copy2(p,b); backups[p]=b
            try:
                self.timings[name]=work()
                if not all(p.is_file() for p in outputs) or not validate():
                    raise RuntimeError(f"{name}: incomplete or invalid output")
                self.records[name]={"status":"completed","signature":signature,"outputs":hashes()}
                self.changed.add(name); self.decisions[name]="ran"
            except BaseException as exc:
                for p in outputs:
                    if p in backups: shutil.copy2(backups[p],p)
                    elif p.exists(): p.unlink()
                error_type = type(exc).__name__
                self.records[name] = {
                    "status": "failed", "signature": signature,
                    "error_type": error_type, "error": str(exc).strip() or error_type,
                }
                self.state["status"]="failed"
                self._save()
                raise
            self._save()
    def complete(self):
        self.state["status"]="completed"; self.state["timings_seconds"]=self.timings
        self._save()

def valid_report(name,p,source,detail=0):
    try:
        def report(n): return load(p/(n+"_evidence.json"))
        if name=="visual":
            d=report(name)
            return (Path(d["source"]).resolve()==source and d["project_id"]==p.name and d["fps"]>0 and d["frames_processed"]>0 and
                    bool(d["sampled_frames"]) and all(Path(x["image"]).is_file() for x in d["sampled_frames"]))
        if name=="semantic":
            d=report(name); v=report("visual")
            return (Path(d["source"]).resolve()==source and d["project_id"]==p.name and
                    d["total_sampled_frames"]==len(v["sampled_frames"]) and d["failures"]==0 and
                    bool(d["observations"]) and all(x["status"]=="ok" and Path(x["image"]).is_file() for x in d["observations"]) and
                    len(d["observations"])+d["skipped_similar_frames"]==len(v["sampled_frames"]))
        if name=="audio":
            d=report(name)
            return Path(d["source"]).resolve()==source and d["status"] in {"completed","no_audio_stream","skipped_silent_audio","skipped_no_probable_speech"} and isinstance(d["segments"],list)
        if name=="fusion":
            d=report("fused"); compact=load(p/"compact_context.json")
            return d==compact and d["project_id"]==p.name and Path(d["source"]).resolve()==source and bool(d["timeline"]) and d["coverage"]["audio_processed"]
        if name=="ocr":
            from sampling import timestamps_for
            d=report(name); obs=d["observations"]
            return (d["project_id"]==p.name and Path(d["source"]).resolve()==source and d["failures"]==0 and
                    d["requested_frames"]==len(obs)==d["completed_frames"] and
                    [x["timestamp"] for x in obs]==timestamps_for(report("fused"),report("visual"),detail) and
                    all(x["status"]=="ok" and Path(x["native_image"]).is_file() for x in obs))
        if name in {"temporal_ocr","spatial_ocr","knowledge"}:
            d=load(p/("technical_evidence.json" if name=="knowledge" else name+".json"))
            return d["project_id"]==p.name and (name=="knowledge" or d["frames"]==report("ocr")["completed_frames"])
    except (OSError,ValueError,KeyError,TypeError,AttributeError):
        return False
    return False
