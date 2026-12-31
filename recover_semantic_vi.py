"""Isolated semantic-only recovery, with bounded inference and resumable checkpoints."""
import argparse
import contextlib
import json
import os
import sys
from pathlib import Path
from pipeline_checkpoint import digest, project_lock
from stage_runner import run_logged
from resources_vi import lease

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"src/analysis"))
from semantic_progress import atomic_json

def recover(project,out,limit=20,*,all_samples=False,max_calls=20,cache_only=False,plan_only=False,
            adaptive=False,threshold=3.0,max_gap=5.0):
    project=Path(project).resolve();out=Path(out).resolve()
    benchmark_root=(ROOT/"benchmarks").resolve()
    if not out.is_relative_to(benchmark_root) or out.is_relative_to(project) or out==benchmark_root:
        raise ValueError("Recovery destination must be a dedicated folder under benchmarks")
    source=project/"visual_evidence.json"
    sha=digest(source)
    original=json.loads(source.read_text(encoding="utf-8-sig"))
    state=json.loads((project/"pipeline_state.json").read_text(encoding="utf-8-sig"))
    if state["stage_records"]["visual"]["outputs"].get(source.name)!=sha or digest(source)!=sha:
        raise ValueError("Original visual report hash mismatch")
    samples=original["sampled_frames"]
    if all_samples:limit=len(samples)
    if not 1<=limit<=len(samples) or max_calls<0 or threshold<=0 or max_gap<=0:raise ValueError("Invalid sample or inference limit")
    original["sampled_frames"]=samples[:limit]
    for s in original["sampled_frames"]:
        if not Path(s["image"]).is_file():raise FileNotFoundError(s["image"])
        if Path(s["image"]).resolve().is_relative_to(out):raise ValueError("Sample located in recovery destination")
    metadata=dict(schema_version=2,project_id=original["project_id"],source_project=str(project),visual_sha256=sha,
                  sample_limit=limit,total_samples=len(samples),scope="semantic_only",truncated=limit<len(samples),
                  adaptive=adaptive,threshold=threshold,max_gap=max_gap)
    out.mkdir(parents=True,exist_ok=True)
    with project_lock(out):
        marker=out/"recovery_metadata.json";visual=out/"visual_evidence.json"
        if marker.exists():
            if json.loads(marker.read_text(encoding="utf-8-sig"))!=metadata:raise ValueError("Recovery settings changed; use a new directory")
            if json.loads(visual.read_text(encoding="utf-8-sig"))!=original:raise ValueError("Recovery visual copy changed")
        else:
            if any(p.name!=".pipeline.lock" for p in out.iterdir()):raise ValueError("Recovery destination is not empty")
            atomic_json(visual,original);atomic_json(marker,metadata)
        env=dict(os.environ,VI_TEST_CACHE=str(out/"cache"),VI_READ_CACHE=str(ROOT/"cache"/"semantic_v3"),VI_MODEL_PIN=str(out/"semantic_model.json"))
        cmd=[sys.executable,"-B",ROOT/"src/analysis/semantic_analyzer.py",visual,"--threshold",threshold,
             "--max-gap",max_gap,"--max-calls",max_calls]
        if adaptive:cmd.append("--adaptive")
        if cache_only:cmd.append("--cache-only")
        if plan_only:cmd.append("--plan-only")
        with (contextlib.nullcontext() if plan_only or cache_only or max_calls==0 else lease()):
            run_logged("semantic_recovery",cmd,env,out/"logs")
        if digest(source)!=sha:raise ValueError("Original visual evidence changed during trial")
        progress=out/"semantic_progress.json"
        result=dict(metadata,status="planned" if plan_only else json.loads(progress.read_text())["status"])
        if not plan_only and result["status"]=="samples_complete" and (out/"semantic_evidence.json").is_file():
            result["status"]="completed"
        print(json.dumps(result,indent=2));return result

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("project");p.add_argument("output")
    g=p.add_mutually_exclusive_group();g.add_argument("--sample-limit",type=int,default=20);g.add_argument("--all-samples",action="store_true")
    p.add_argument("--max-calls",type=int,default=20);p.add_argument("--cache-only",action="store_true")
    p.add_argument("--plan-only",action="store_true");p.add_argument("--adaptive",action="store_true")
    p.add_argument("--threshold",type=float,default=3.0);p.add_argument("--max-gap",type=float,default=5.0)
    a=p.parse_args()
    recover(a.project,a.output,a.sample_limit,all_samples=a.all_samples,max_calls=a.max_calls,
            cache_only=a.cache_only,plan_only=a.plan_only,adaptive=a.adaptive,threshold=a.threshold,max_gap=a.max_gap)
