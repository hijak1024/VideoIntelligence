"""Conservative position-matched OCR changes. No action inference."""
import argparse
import json
import math
import re
from difflib import SequenceMatcher
from pathlib import Path

NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
def norm(s):
    return " ".join(s.casefold().split())

def rect(d):
    b = d.get("normalized_box")
    if not b or len(b) < 4:
        return None
    xs, ys = zip(*b)
    q = (min(xs), min(ys), max(xs), max(ys))
    if not all(math.isfinite(x) for x in q) or q[2]<=q[0] or q[3]<=q[1]:
        return None
    return q

def midpoint(b):
    return ((b[0]+b[2])/2,(b[1]+b[3])/2)

def iou(a,b):
    w=max(0,min(a[2],b[2])-max(a[0],b[0]))
    h=max(0,min(a[3],b[3])-max(a[1],b[1]))
    inter=w*h
    return inter/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)

def detections(frame):
    return [d for d in frame.get("detections",[]) if (d.get("confidence") or 0)>=.8 and d.get("text","").strip() and rect(d)]

def label_for(value, entries):
    b=rect(value); x,y=midpoint(b)
    candidates=[]
    for d in entries:
        if not any(c.isalpha() for c in d["text"]) or NUMBER.fullmatch(d["text"].strip()):
            continue
        r=rect(d); _,cy=midpoint(r)
        gap=b[0]-r[2]
        if -.005<=gap<=.17 and abs(y-cy)<=max(.005, (b[3]-b[1])*.55):
            candidates.append((abs(y-cy)*3+max(0,gap), d))
    candidates.sort(key=lambda v:v[0])
    if not candidates or (len(candidates)>1 and candidates[1][0]-candidates[0][0]<.012):
        return None
    return candidates[0][1]

def solve(report):
    frames=sorted((f for f in report["observations"] if f.get("status")=="ok"),key=lambda f:f["timestamp"])
    events=[]; tracks=[]; next_id=0; previous=[]; prior_frame=None
    for frame in frames:
        current=detections(frame)
        matches=[]; used_a=set(); used_b=set(); assigned={}
        if prior_frame is not None:
            for i,(d,tid) in enumerate(previous):
                for j,e in enumerate(current):
                    a,b=rect(d),rect(e); overlap=iou(a,b)
                    p,q=midpoint(a),midpoint(b)
                    dist=math.dist(p,q)
                    if overlap>=.30 or (dist<.008 and norm(d["text"])==norm(e["text"])):
                        matches.append((overlap+.15*(norm(d["text"])==norm(e["text"]))-dist,i,j))
            for _,i,j in sorted(matches,reverse=True):
                if i in used_a or j in used_b: continue
                used_a.add(i); used_b.add(j)
                d,tid=previous[i]; e=current[j]; assigned[j]=tid
                old,new=d["text"].strip(),e["text"].strip()
                if norm(old)==norm(new): continue
                numeric=bool(NUMBER.fullmatch(old) and NUMBER.fullmatch(new))
                if numeric and float(old)==float(new): continue
                # Never suppress differing numbers as OCR typos.
                if not numeric and not (any(c.isdigit() for c in old+new)) and SequenceMatcher(None,norm(old),norm(new)).ratio()>=.85:
                    continue
                event={"track_id":tid,"start":prior_frame["timestamp"],"end":frame["timestamp"],
                       "before":old,"after":new,"before_box":d["normalized_box"],"after_box":e["normalized_box"],
                       "before_confidence":d["confidence"],"after_confidence":e["confidence"],
                       "kind":"numeric_change_candidate" if numeric else "text_change_candidate"}
                if numeric:
                    a=label_for(d,[v for v,_ in previous]); b=label_for(e,current)
                    if a and b and norm(a["text"])==norm(b["text"]) and iou(rect(a),rect(b))>=.3:
                        event["label_candidate"]=b["text"]
                        event["label_box"]=b["normalized_box"]
                events.append(event)
        for j,d in enumerate(current):
            if j not in assigned:
                assigned[j]=next_id; next_id+=1
                tracks.append({"track_id":assigned[j],"first_seen":frame["timestamp"],"last_seen":frame["timestamp"],"observations":0})
            t=tracks[assigned[j]]; t["last_seen"]=frame["timestamp"]; t["observations"]+=1
        previous=[(d,assigned[j]) for j,d in enumerate(current)]; prior_frame=frame
    return {"schema_version":"1", "project_id":report["project_id"],"frames":len(frames),"tracks":tracks,"events":events,
      "limitations":["Adjacent sampled frames only; requested seek timestamps.","Spatial matching can confuse nearby controls or scrolling.","Numbers and nearby labels are candidate associations, not verified parameter edits.","OCR changes may be recognition errors."]}

def main(project):
    p=Path(project); data=json.loads((p/"ocr_evidence.json").read_text(encoding="utf-8-sig"))
    out=solve(data); tmp=p/"spatial_ocr.tmp"; tmp.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8"); tmp.replace(p/"spatial_ocr.json")
    print(json.dumps({"frames":out["frames"],"tracks":len(out["tracks"]),"changes":len(out["events"]),"numeric_candidates":sum(e["kind"]=="numeric_change_candidate" for e in out["events"]),"associated_labels":sum("label_candidate" in e for e in out["events"])}))
if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("project"); main(ap.parse_args().project)
