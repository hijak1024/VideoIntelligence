"""Upgrade 3: isolated, cache-first, coarse-to-fine semantic recovery."""
import argparse
import contextlib
import hashlib
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"src/analysis"))
from pipeline_checkpoint import digest, project_lock
from resources_vi import lease
from semantic_progress import atomic_json
import semantic_backend as backend
from intelligent_sampling_vi import build_plan, coverage, refinement, PROFILES

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))

def code_id():
    files=[Path(__file__),ROOT/"src/analysis/intelligent_sampling_vi.py",
           ROOT/"src/analysis/semantic_backend.py",ROOT/"src/analysis/ollama_local.py"]
    return hashlib.sha256("".join(digest(p) for p in files).encode()).hexdigest()

def exact_cache(path,roots,pin=None):
    name=backend.cache_key(Path(path).read_bytes())+".json"
    for label,root in roots:
        p=root/name
        if p.is_file():
            try:
                value=backend.validate(read(p))
                saved=value.get("_model_digest")
                if pin and saved and saved!=pin:continue
                return dict(value,_cache_provenance="digest_recorded" if saved else "legacy_tag_only"),label
            except (ValueError,OSError,UnicodeError):continue
    return None

def verify_image(row):
    if digest(Path(row["image"]))!=row["sha256"]:
        raise ValueError(f"Sample bytes changed: {row['index']}; use a fresh destination")

def setup(project,out,profile,max_gap,refine_limit,reuse):
    project=Path(project).resolve();out=Path(out).resolve();parent=(ROOT/"benchmarks").resolve()
    if out==parent or not out.is_relative_to(parent) or out.is_relative_to(project) or project.is_relative_to(out):
        raise ValueError("Choose a separate recovery destination under benchmarks")
    src=project/"visual_evidence.json"
    sha=digest(src);state=read(project/"pipeline_state.json");visual=read(src)
    if state["stage_records"]["visual"]["outputs"].get(src.name)!=sha or digest(src)!=sha:
        raise ValueError("Source visual checkpoint checksum mismatch")
    if any(Path(s["image"]).resolve().is_relative_to(out) for s in visual["sampled_frames"]):
        raise ValueError("Source frames overlap output")
    roots=[("v3_cache",out/"cache"/"semantic_v3")]
    prior_pin=None
    if reuse:
        reuse=Path(reuse).resolve()
        if reuse==out or reuse.is_relative_to(out) or out.is_relative_to(reuse) or not reuse.is_relative_to(parent):
            raise ValueError("Upgrade 2 recovery folder must be a separate benchmark")
        prior=read(reuse/"recovery_metadata.json")
        if prior.get("schema_version")!=2 or prior.get("visual_sha256")!=sha or prior.get("project_id")!=visual["project_id"]:
            raise ValueError("Upgrade 2 recovery source does not match")
        pinfile=reuse/"semantic_model.json"
        if pinfile.exists():
            p=read(pinfile)
            if p.get("model")!=backend.MODEL or not p.get("digest"):raise ValueError("Invalid Upgrade 2 model pin")
            prior_pin=p["digest"]
        roots.append(("v2_recovery_cache",reuse/"cache"/"semantic_v3"))
    roots.append(("original_cache",ROOT/"cache"/"semantic_v3"))
    metadata=dict(schema="vi-recovery/3",project_id=visual["project_id"],source_project=str(project),visual_sha256=sha,
        code_sha256=code_id(),profile=profile,max_gap=max_gap,refine_limit=refine_limit,
        reuse_v2=str(reuse) if reuse else None,reuse_v2_digest=prior_pin,model=backend.MODEL)
    return project,out,src,visual,metadata,roots,prior_pin

def initialize(out,visual,metadata,prior_pin):
    marker=out/"recovery_v3.json";planfile=out/"intelligent_plan.json"
    if marker.exists():
        saved=read(marker)
        if saved.get("settings")!=metadata or saved.get("plan_sha256")!=digest(planfile):
            raise ValueError("Recovery plan/settings changed; use a new directory")
        plan=read(planfile)
        # Guard all inputs, including unsampled frames, against changed source.
        for row in plan["rows"]:verify_image(row)
    else:
        if any(p.name!=".pipeline.lock" for p in out.iterdir()):
            raise ValueError("Destination is nonempty; choose a new folder, never reuse a V2 folder")
        plan=build_plan(visual["sampled_frames"],metadata["profile"],metadata["max_gap"])
        atomic_json(planfile,plan);atomic_json(marker,dict(settings=metadata,plan_sha256=digest(planfile)))
    pin=out/"semantic_model.json"
    if prior_pin and not pin.exists():atomic_json(pin,dict(model=backend.MODEL,digest=prior_pin))
    return plan

@contextlib.contextmanager
def ledger(out):
    with contextlib.closing(sqlite3.connect(out/"semantic_v3.sqlite3",timeout=30)) as db:
        db.execute("PRAGMA synchronous=FULL")
        db.execute("CREATE TABLE IF NOT EXISTS observations (idx INTEGER PRIMARY KEY, sha TEXT NOT NULL, payload TEXT NOT NULL)")
        db.commit()
        yield db

def existing(db,plan):
    result={}
    for idx,sha,payload in db.execute("SELECT idx,sha,payload FROM observations"):
        if not 0<=idx<len(plan["rows"]) or plan["rows"][idx]["sha256"]!=sha:raise ValueError("Ledger sample mismatch")
        rec=json.loads(payload)
        if rec["index"]!=idx or rec["image_sha256"]!=sha:raise ValueError("Ledger record mismatch")
        backend.validate(rec["description"]);result[idx]=rec
    return result

def record(db,row,value,origin,phase,observed):
    rec=dict(index=row["index"],frame=row["frame"],time=row["time"],image=row["image"],image_sha256=row["sha256"],
             scene=row["scene"],phase=phase,origin=origin,description=value)
    with db:db.execute("INSERT INTO observations VALUES(?,?,?)",(row["index"],row["sha256"],json.dumps(rec,ensure_ascii=True)))
    observed[row["index"]]=rec
    return rec

def publish(out,metadata,plan,observed,refined,status,calls,error=None):
    ids=sorted(observed); target=set(plan["coarse"])|{r["index"] for r in refined}
    cov=coverage(plan["rows"],ids)
    state=dict(status=status,phase="coarse" if not set(plan["coarse"])<=set(ids) else "refinement",
               total_samples=len(plan["rows"]),coarse_selected=len(plan["coarse"]),refinement_selected=len(refined),
               completed_observations=len(ids),pending=len(target-set(ids)),new_requests_this_run=calls,coverage=cov)
    if error:state["error"]=str(error)
    atomic_json(out/"semantic_progress_v3.json",state)
    # Temporal fusion is a point-observation index, not inferred continuous events.
    terms={}
    for i in ids:
        rec=observed[i]
        for key in ("visible_objects","visible_actions","visible_text","software_interface","technical_workflow_evidence"):
            for text in rec["description"].get(key,[]):
                norm=text.strip().casefold()
                if norm:
                    entry=terms.setdefault((key,norm),dict(kind=key,label=text,observations=[]))
                    if not entry["observations"] or entry["observations"][-1]["index"]!=i:
                        entry["observations"].append(dict(index=i,time=rec["time"],frame=rec["frame"]))
    report=dict(schema="vi-temporal-observations/1",status=status,project_id=metadata["project_id"],visual_sha256=metadata["visual_sha256"],
                coverage=state,observations=[observed[i] for i in ids],term_index=list(terms.values()),
                limitation="Only sampled point observations. Similarity does not transfer semantics, and unobserved intervals are unknown.")
    atomic_json(out/"temporal_observations_v3.json",report)
    candidate_ids=sorted(set(plan["coarse"])|set(ids))
    refs=[dict(index=i,time=plan["rows"][i]["time"],frame=plan["rows"][i]["frame"],path=plan["rows"][i]["image"],
               sha256=plan["rows"][i]["sha256"],scene=plan["rows"][i]["scene"],observed=i in observed,
               description=observed[i]["description"] if i in observed else None,
               origin=observed[i]["origin"] if i in observed else "visual_selection_only",
               selection_reasons=plan["rows"][i]["reasons"]) for i in candidate_ids]
    atomic_json(out/"reference_candidates_v3.json",dict(schema="vi-reference-candidates/1",status=status,
        project_id=metadata["project_id"],visual_sha256=metadata["visual_sha256"],synthetic=False,candidates=refs,
        limitation="Local source frame references; no identity, license, camera calibration or geometry verification."))
    return state

def recover(project,out,profile="general",max_gap=None,refine_limit=None,reuse=None,plan_only=False,cache_only=False,max_calls=0):
    if max_calls<0 or (refine_limit is not None and refine_limit<0):raise ValueError("Negative budget")
    project,out,src,visual,meta,roots,prior_pin=setup(project,out,profile,max_gap,refine_limit,reuse)
    out.mkdir(parents=True,exist_ok=True)
    with project_lock(out):
        plan=initialize(out,visual,meta,prior_pin)
        pinfile=out/"semantic_model.json"
        pin=read(pinfile)["digest"] if pinfile.exists() else None
        with ledger(out) as db:
            obs=existing(db,plan)
            if any(pin and r["description"].get("_model_digest") and r["description"]["_model_digest"]!=pin for r in obs.values()):
                raise ValueError("Ledger model digest differs from pinned model")
            cached=sum(i not in obs and exact_cache(plan["rows"][i]["image"],roots,pin) is not None for i in plan["coarse"])
            known=sum(i in obs for i in plan["coarse"])
            # Reuse distinct exact-image observations outside the chosen coarse set;
            # never spend inference on these or copy a description to merely similar images.
            represented={plan["rows"][i]["sha256"] for i in set(plan["coarse"])|set(obs)}
            supplemental=[]
            for row in plan["rows"]:
                if row["sha256"] in represented:continue
                if exact_cache(row["image"],roots,pin):
                    supplemental.append(row["index"]);represented.add(row["sha256"])
            estimate=dict(status="planned",profile=profile,coverage=plan["coverage"],already_observed=known,
                          cached_unprocessed=cached,supplemental_cache_candidates=len(supplemental),estimated_coarse_uncached=len(plan["coarse"])-known-cached,
                          maximum_refinement=(refine_limit if refine_limit is not None else __import__("math").ceil(len(plan["coarse"])*plan["settings"]["refine_fraction"])),
                          note="Refinement is conditional; estimates exclude retries and future duplicate cache hits.")
            atomic_json(out/"workload_v3.json",estimate)
            if plan_only:
                print(json.dumps(estimate,indent=2));return estimate
            # Keep V2 code and cache behavior intact; configure only this process.
            old_cache=backend.CACHE;old_session=backend.SESSION
            old_env={k:os.environ.get(k) for k in ("VI_MODEL_PIN","VI_READ_CACHE")}
            os.environ["VI_MODEL_PIN"]=str(pinfile);os.environ.pop("VI_READ_CACHE",None)
            backend.CACHE=roots[0][1];backend.SESSION=backend.Session(max_calls,cache_only)
            log_dir=out/"logs";log_dir.mkdir(exist_ok=True)
            import uuid
            log=log_dir/("recovery-v3-"+uuid.uuid4().hex+".jsonl")
            refined=[];status="paused";err=None
            def event(value):
                with log.open("a",encoding="utf-8") as f:f.write(json.dumps(value,ensure_ascii=True)+"\n");f.flush();os.fsync(f.fileno())
            def pin_cache(value):
                saved=value.get("_model_digest")
                if saved:
                    if backend.SESSION.digest and backend.SESSION.digest!=saved:raise ValueError("Cache digest mismatch")
                    if not backend.SESSION.digest:
                        backend.SESSION.digest=saved
                        atomic_json(pinfile,dict(model=backend.MODEL,digest=saved))
            def process(indices,phase,allow_live=True):
                # Scan all cache hits before spending budget, even if early frame is missing.
                for i in indices:
                    if i in obs:continue
                    row=plan["rows"][i];verify_image(row)
                    hit=exact_cache(row["image"],roots,backend.SESSION.digest)
                    if hit:
                        pin_cache(hit[0]);verify_image(row);record(db,row,*hit,phase,obs);event(dict(index=i,origin=hit[1],phase=phase))
                missing=[i for i in indices if i not in obs]
                if not allow_live or cache_only or backend.SESSION.calls>=max_calls or not missing:return
                with lease():
                    for i in missing:
                        if backend.SESSION.calls>=max_calls:break
                        row=plan["rows"][i];verify_image(row)
                        hit=exact_cache(row["image"],roots,backend.SESSION.digest)
                        if hit:value,origin=hit
                        else:
                            try:value,was_cached=backend.describe(row["image"])
                            except backend.InferencePaused:break
                            origin="v3_cache" if was_cached else "new_inference"
                        pin_cache(value);verify_image(row);record(db,row,value,origin,phase,obs)
                        event(dict(index=i,phase=phase,origin=origin,diagnostics=value.get("_diagnostics")))
                        print(f"{phase} {i+1}/{len(plan['rows'])}: {origin}; new requests={backend.SESSION.calls}",flush=True)
            try:
                process(supplemental,"supplemental_cache",False)
                process(plan["coarse"],"coarse")
                if set(plan["coarse"])<=set(obs):
                    rfile=out/"refinement_plan.json"
                    proposal=refinement(plan,{i:r["description"] for i,r in obs.items()},refine_limit)
                    if rfile.exists():
                        refined=read(rfile)
                        if refined!=proposal:raise ValueError("Refinement plan changed; inspect ledger")
                    else:refined=proposal;atomic_json(rfile,refined)
                    process([r["index"] for r in refined],"refinement")
                    if all(r["index"] in obs for r in refined):status="completed"
                if digest(src)!=meta["visual_sha256"]:raise ValueError("Original visual evidence changed during recovery")
            except BaseException as exc:
                status="failed";err=f"{type(exc).__name__}: {exc}";event(dict(status=status,error=err))
                raise
            finally:
                calls=backend.SESSION.calls
                backend.CACHE=old_cache;backend.SESSION=old_session
                for k,v in old_env.items():
                    if v is None:os.environ.pop(k,None)
                    else:os.environ[k]=v
                result=publish(out,meta,plan,obs,refined,status,calls,err)
                event(dict(status=status,requests=calls,observations=len(obs)))
            print(json.dumps(result,indent=2));return result

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("project");p.add_argument("output");p.add_argument("--profile",choices=PROFILES,default="general")
    p.add_argument("--max-gap",type=float);p.add_argument("--refine-limit",type=int);p.add_argument("--reuse-v2",type=Path)
    p.add_argument("--plan-only",action="store_true");p.add_argument("--cache-only",action="store_true")
    p.add_argument("--max-calls",type=int,default=0,help="New generation requests, including retries; default zero")
    a=p.parse_args()
    recover(a.project,a.output,a.profile,a.max_gap,a.refine_limit,a.reuse_v2,a.plan_only,a.cache_only,a.max_calls)
