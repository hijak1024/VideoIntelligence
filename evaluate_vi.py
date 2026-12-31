"""Deterministic candidate evaluation. Human reference labels are required for accuracy claims."""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path

def read(p): return json.loads(Path(p).read_text(encoding="utf-8-sig"))
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def norm(s): return " ".join(re.findall(r"\w+",s.casefold()))

def edit_distance(ref,hyp):
    previous=list(range(len(hyp)+1))
    for i,a in enumerate(ref,1):
        current=[i]
        for j,b in enumerate(hyp,1):
            current.append(min(previous[j]+1,current[-1]+1,previous[j-1]+(a!=b)))
        previous=current
    return previous[-1]

def speech_score(reference,hypothesis):
    ref=norm(reference).split(); hyp=norm(hypothesis).split()
    edits=edit_distance(ref,hyp)
    return dict(reference_words=len(ref),hypothesis_words=len(hyp),edits=edits,
                wer=edits/len(ref) if ref else None, false_positive_words=len(hyp) if not ref else 0)

def temporal_score(reference,prediction,tolerance=1.0):
    if not math.isfinite(tolerance) or tolerance<0: raise ValueError("Invalid tolerance")
    # Match compatible labels one-to-one, maximizing cardinality. Predictions outside
    # the labeled interval must be filtered by the caller.
    def matches(a,b):
        return (norm(a["before"])==norm(b["before"]) and norm(a["after"])==norm(b["after"])
                and abs(a["start"]-b["start"])<=tolerance and abs(a["end"]-b["end"])<=tolerance)
    edges=[[j for j,b in enumerate(prediction) if matches(a,b)] for a in reference]
    owner={}
    def augment(i,seen):
        for j in edges[i]:
            if j in seen: continue
            seen.add(j)
            if j not in owner or augment(owner[j],seen): owner[j]=i; return True
        return False
    tp=sum(augment(i,set()) for i in range(len(reference)))
    fp=len(prediction)-tp; fn=len(reference)-tp
    return dict(tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn) if tp+fn else None,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None)

def prepare(project):
    p=Path(project); speech=read(p/"audio_evidence.json"); spatial=read(p/"spatial_ocr.json")
    visual=read(p/"visual_evidence.json")
    return dict(schema="vi.labels/1",project_id=visual["project_id"],reference_kind="unlabeled",
                source=visual["source"],duration_seconds=visual["duration_estimate"],
                source_identity=sha(p/"visual_evidence.json"),
                speech_regions=[dict(start=0,end=visual["duration_estimate"],reference_text=None)],
                ui_regions=[dict(start=0,end=visual["duration_estimate"],reference_events=None)],
                candidate_review=dict(speech=[dict(start=s["start"],end=s["end"],text=s["text"]) for s in speech["segments"]],
                                      ui=spatial["events"]),
                instructions="Inspect original audio and frames. Split into fully labeled regions if needed; use empty text/events for confirmed negatives, null for unknown. Mark reference_kind human only after independent annotation.")

def evaluate(project,labels):
    p=Path(project); a=read(p/"audio_evidence.json"); s=read(p/"spatial_ocr.json")
    visual=read(p/"visual_evidence.json")
    if labels["project_id"]!=visual["project_id"] or labels["source_identity"]!=sha(p/"visual_evidence.json"):
        raise ValueError("Labels do not match visual evidence identity")
    def validated_regions(regions):
        prior=0
        for r in sorted(regions,key=lambda r:r["start"]):
            start,end=r["start"],r["end"]
            if not all(math.isfinite(x) for x in (start,end)) or not prior<=start<end<=visual["duration_estimate"]+0.01:
                raise ValueError("Invalid or overlapping annotation regions")
            prior=end; yield r
    speech=[]; ui=[]
    # Assign each segment/event by midpoint so adjacent labels do not double count.
    def within(row,r): return r["start"]<=(row["start"]+row["end"])/2<r["end"]
    for r in validated_regions(labels["speech_regions"]):
        if r["reference_text"] is None: continue
        hyp=" ".join(row["text"] for row in a["segments"] if within(row,r))
        speech.append(dict(start=r["start"],end=r["end"],**speech_score(r["reference_text"],hyp)))
    for r in validated_regions(labels["ui_regions"]):
        refs=r["reference_events"]
        if refs is None: continue
        if not all(within(row,r) for row in refs): raise ValueError("UI reference outside its labeled region")
        ui.append(dict(start=r["start"],end=r["end"],**temporal_score(refs,[row for row in s["events"] if within(row,r)])))
    words=sum(r["reference_words"] for r in speech)
    fp=sum(r["fp"] for r in ui); fn=sum(r["fn"] for r in ui); tp=sum(r["tp"] for r in ui)
    return dict(project_id=labels["project_id"],source_identity=labels["source_identity"],
                reference_kind=labels["reference_kind"],speech=speech,ui=ui,
                speech_wer=sum(r["edits"] for r in speech if r["reference_words"])/words if words else None,
                negative_control_words=sum(r["false_positive_words"] for r in speech if not r["reference_words"]) if any(not r["reference_words"] for r in speech) else None,
                positive_speech_regions=sum(bool(r["reference_words"]) for r in speech),
                negative_speech_regions=sum(not r["reference_words"] for r in speech),
                ui_f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                status="scored_human_regions" if labels["reference_kind"]=="human" and (speech or ui) else "not_human_verified")

def recommend(rows,installed,baseline,task="speech",tolerance=0.0):
    """Offline decision only. Comparable labeled data, verified model IDs and no regressions."""
    if task not in {"speech","ui"}: raise ValueError("Unknown task")
    if not math.isfinite(tolerance) or tolerance<0: raise ValueError("Invalid quality tolerance")
    quality="speech_wer" if task=="speech" else "ui_error"
    base=next((r for r in rows if r["model_id"]==baseline),None)
    if not base: return dict(status="blocked",reason="Baseline not measured")
    def valid(r):
        return (r.get("model_id") in installed and r.get("reference_kind")=="human"
                and isinstance(r.get("reference_sha256"),str) and len(r["reference_sha256"])==64
                and isinstance(r.get("environment_id"),str) and bool(r["environment_id"])
                and isinstance(r.get("seconds"),(int,float)) and math.isfinite(r["seconds"]) and r["seconds"]>0
                and isinstance(r.get(quality),(int,float)) and math.isfinite(r[quality]) and r[quality]>=0
                and isinstance(r.get("negative_errors"),int) and r["negative_errors"]>=0
                and r.get("positive_regions",0)>0 and r.get("negative_regions",0)>0)
    if not valid(base): return dict(status="blocked",reason="Comparable labeled baseline and negative controls required")
    eligible=[r for r in rows if valid(r) and r["reference_sha256"]==base["reference_sha256"]
              and r["environment_id"]==base["environment_id"] and r[quality]<=base[quality]+tolerance
              and r["negative_errors"]<=base["negative_errors"]]
    chosen=min(eligible,key=lambda r:(r["seconds"],r["model_id"]))
    return dict(status="recommendation_only",model_id=chosen["model_id"],baseline=baseline,
                speedup=base["seconds"]/chosen["seconds"],quality_metric=quality,quality=chosen[quality],
                environment_id=base["environment_id"],note="Does not install models or change defaults")

def write_new(path,data):
    with Path(path).open("x",encoding="utf-8") as f: json.dump(data,f,indent=2,ensure_ascii=False)

if __name__=="__main__":
    ap=argparse.ArgumentParser(); sp=ap.add_subparsers(dest="command",required=True)
    p=sp.add_parser("prepare"); p.add_argument("project"); p.add_argument("output")
    p=sp.add_parser("score"); p.add_argument("project"); p.add_argument("labels"); p.add_argument("output")
    p=sp.add_parser("rank"); p.add_argument("measurements"); p.add_argument("output")
    a=ap.parse_args()
    if a.command=="prepare": result=prepare(a.project)
    elif a.command=="score": result=evaluate(a.project,read(a.labels))
    else:
        data=read(a.measurements); result=recommend(data["runs"],data["installed_model_ids"],data["baseline_model_id"],data["task"])
    write_new(a.output,result)
    print(json.dumps({k:v for k,v in result.items() if k not in {"candidate_review","speech","ui"}},indent=2))
