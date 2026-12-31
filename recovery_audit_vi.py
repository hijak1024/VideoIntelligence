"""Read-only failure/cache audit. Write a separate report only with --output."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"src/analysis"))
from semantic_backend import cache_key, validate, MODEL

def audit(folder,cache_root=None):
    folder=Path(folder)
    state=json.loads((folder/"pipeline_state.json").read_text(encoding="utf-8-sig"))
    visual_path=folder/"visual_evidence.json"
    visual=json.loads(visual_path.read_text(encoding="utf-8-sig"))
    expected=state["stage_records"]["visual"]["outputs"].get("visual_evidence.json")
    actual=hashlib.sha256(visual_path.read_bytes()).hexdigest()
    samples=visual["sampled_frames"]
    cache=Path(cache_root or ROOT/"cache"/"semantic_v3")
    available=hits=corrupt=0
    for s in samples:
        # On Windows inspect the original referenced image, never copy or change it.
        p=Path(s["image"])
        if not p.is_file(): continue
        available+=1
        item=cache/(cache_key(p.read_bytes())+".json")
        if item.is_file():
            try:
                validate(json.loads(item.read_text(encoding="utf-8-sig"))); hits+=1
            except (ValueError,OSError,UnicodeError): corrupt+=1
    semantic=state["stage_records"].get("semantic",{})
    return dict(project_id=visual["project_id"],duration_seconds=visual["duration_estimate"],
                frames=visual["frames_processed"],samples=len(samples),motion_observations=len(visual.get("motion_observations",[])),
                visual_sha256=actual,visual_hash_matches=actual==expected,
                historical_error=semantic.get("error"),historical_error_type=semantic.get("error_type"),
                model=MODEL,available_sample_images=available,valid_cache_matches=hits,
                invalid_cache_matches=corrupt,cache_matches_status="evaluated" if available else "images_unavailable",
                semantic_report_present=(folder/"semantic_evidence.json").is_file(),
                logs=[p.name for p in sorted((folder/"logs").glob("*.log"))][:100],
                diagnosis="unknown; empty error cannot establish a cause" if not semantic.get("error") else "review recorded error",
                limitation="Current cache uses current prompt/model tag; cache availability does not prove historical processing.")
if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("project",type=Path); ap.add_argument("--output",type=Path); a=ap.parse_args()
    result=audit(a.project)
    text=json.dumps(result,indent=2)
    if a.output:
        out=a.output.resolve()
        if out.is_relative_to(a.project.resolve()): ap.error("Output must be outside the original project")
        with out.open("x",encoding="utf-8") as f: f.write(text)
    print(text)
