"""Local evidence index. No video text is interpreted as code."""
import argparse
import contextlib
import hashlib
import json
import re
import sqlite3
from collections import Counter
from bisect import bisect_left, bisect_right
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DB = ROOT / "cache/knowledge.sqlite3"
OPS = {
    "select all": "bpy.ops.mesh.select_all",
    "subdivide": "bpy.ops.mesh.subdivide",
    "inset": "bpy.ops.mesh.inset",
    "extrude": "bpy.ops.mesh.extrude_region",
    "rotate": "bpy.ops.transform.rotate",
    "scale": "bpy.ops.transform.resize",
    "bevel": "bpy.ops.mesh.bevel",
    "merge": "bpy.ops.mesh.merge",
    "shade smooth": "bpy.ops.object.shade_smooth",
    "add cube": "bpy.ops.mesh.primitive_cube_add",
}
ALIASES = {"resize":"scale", "turn":"rotate", "chamfer":"bevel", "spin":"rotate",
           "translate":"move", "remove":"delete", "insert":"add", "divide":"subdivide",
           "enlarge":"scale", "save":"export", "join":"merge"}
ACTIONS = re.compile(r"\b("+"|".join([*OPS,*ALIASES,"move","delete","set","enable","disable",
    "convert","increase","decrease","create","switch","shrink","expand","connect","load","export","apply","add","change","open","hit","press","click","cut","align","duplicate"])+r")\b", re.I)
PARAM = re.compile(r"\b([a-z][\w-]{1,28})\s*(?:[:=]|\s+to\s+|\s+by\s+)\s*(-?\d+(?:\.\d+)?)\s*(mm|cm|px|deg|%|\u00b0|m\b)?",re.I)

def terms(text):
    return {ALIASES.get(w,w) for w in re.findall(r"\w+",text.casefold()) if len(w)>1}

def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

def compare(a,b):
    import cv2
    x,y=[cv2.imread(str(p),cv2.IMREAD_GRAYSCALE) for p in (a,b)]
    if x is None or y is None or x.shape!=y.shape:
        return None
    delta=cv2.absdiff(x,y)
    return dict(mean_abs=round(float(delta.mean()),3),
                changed_fraction=round(float((delta>16).mean()),5))

def extract(p):
    technical=read(p/"technical_evidence.json")
    frames=read(p/"ocr_evidence.json")["observations"]
    speech=technical["speech_segments"]
    timeline=technical["timeline"]
    samples=read(p/"visual_evidence.json")["sampled_frames"]
    diffs={}
    rows=[]
    frame_times=[f["timestamp"] for f in frames]
    starts=[s["start"] for s in timeline]
    ends=[s["end"] for s in timeline]
    sample_times=[s["time"] for s in samples]
    changes=technical["change_candidates"]
    change_ends=[c["end"] for c in changes]
    def ordered(xs): return all(a<=b for a,b in zip(xs,xs[1:]))
    frame_ordered=ordered(frame_times)
    scene_ordered=ordered(starts) and ordered(ends)
    sample_ordered=ordered(sample_times)
    change_ordered=ordered(change_ends)
    for segment in speech or timeline:
        a,b=segment["start"],segment["end"]
        if b<=a: continue
        scenes=(timeline[bisect_right(ends,a):bisect_left(starts,b)]
                if scene_ordered else [s for s in timeline if s["start"]<b and s["end"]>a])
        text=segment.get("text") if speech else " ".join(segment["workflow_candidates"])
        if not text: continue
        nearby=(frames[bisect_left(frame_times,a-.5):bisect_right(frame_times,b+.75)]
                if frame_ordered else [f for f in frames if a-.5<=f["timestamp"]<=b+.75])
        labels=[d["text"] for f in nearby for d in f["detections"] if (d.get("confidence") or 0)>=.93]
        ocr=" ".join(labels).casefold()
        corrected=text
        # Only suggest a homophone when the adjacent caption includes the key.
        if re.search(r"\b(hit|press)\s+tab\b",ocr):
            corrected=re.sub(r"(?i)\b(hit|press) tap\b",r"\1 Tab",text)
        matches=list(ACTIONS.finditer(corrected))
        if not speech and not matches:
            # Retain non-imperative visual descriptions for retrieval only.
            rows.append(dict(start=a,end=b,operation="observation",parameters=[],api=None,
                             source="vision",raw=text[:500],scene=segment["scene"][:260],
                             status="unverified"))
        for i,m in enumerate(matches):
            op=m[0].lower()
            op=ALIASES.get(op,op)
            phrase=corrected[m.start():matches[i+1].start() if i+1<len(matches) else None]
            params=[dict(name=k.lower(),value=float(v),unit=u.lower()) for k,v,u in PARAM.findall(phrase)]
            if sample_ordered:
                i_left=bisect_right(sample_times,a)-1; i_right=bisect_left(sample_times,b)
                left=samples[i_left] if i_left>=0 else None
                right=samples[i_right] if i_right<len(samples) else None
            else:
                left=next((s for s in reversed(samples) if s["time"]<=a),None)
                right=next((s for s in samples if s["time"]>=b),None)
            change=None
            if left and right:
                pair=left["time"],right["time"]
                if pair not in diffs:
                    diffs[pair]=compare(left["image"],right["image"])
                change=dict(times=pair,metrics=diffs[pair])
            shortcut=re.search(r"(?i)\b(?:hit|press)\s+((?:(?:ctrl|alt|shift)-)*(?:tab|[a-z0-9]))\b",corrected)
            rows.append(dict(start=a,end=b,operation=op,parameters=params,api=OPS.get(op),
                shortcut=shortcut[1] if shortcut else None,alternative=bool(re.search(r"(?i)\balternatively\b",text)),
                source="speech" if speech else "vision",raw=text[:500],
                correction=corrected[:500] if corrected!=text else None,
                captions=[x[:120] for x in labels if terms(x)&terms(corrected)][:5],
                scene=scenes[0]["scene"][:260] if scenes else "",
                visual_support=any(op in str(s["workflow_candidates"]).lower() for s in scenes),
                changes=[{k:c[k] for k in ("start","end","before","after")}
                         for c in (changes[bisect_left(change_ends,a):bisect_right(change_ends,b)]
                                   if change_ordered else changes) if a<=c["end"]<=b][:4],
                comparison=change, status="unverified"))
    return rows

@contextlib.contextmanager
def database():
    with contextlib.closing(sqlite3.connect(DB,timeout=10)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS videos(id TEXT PRIMARY KEY, signature TEXT, steps TEXT)")
        db.execute("CREATE TABLE IF NOT EXISTS proofs(method TEXT PRIMARY KEY, report TEXT)")
        yield db

def index(p):
    p=Path(p)
    h=hashlib.sha256(Path(__file__).read_bytes())
    for name in ("technical_evidence","visual_evidence","ocr_evidence"):
        h.update((p/(name+".json")).read_bytes())
    signature=h.hexdigest()
    with database() as db:
        if db.execute("SELECT 1 FROM videos WHERE id=? AND signature=?",(p.name,signature)).fetchone():
            return "reused"
        steps=extract(p)
        db.execute("INSERT OR REPLACE INTO videos VALUES(?,?,?)",(p.name,signature,json.dumps(steps)))
    return len(steps)

def latent_scores(steps,wanted):
    """Bounded local latent semantic analysis over candidate descriptions."""
    import numpy as np
    if not wanted or len(steps)<4 or len(steps)>512:
        return [0.0]*len(steps)
    docs=[terms(s["raw"]+" "+s["scene"]+" "+s["operation"]) for s in steps]
    counts=Counter(word for doc in docs for word in sorted(doc))
    vocab=[word for word,_ in counts.most_common(1024)]
    if not wanted.intersection(vocab): return [0.0]*len(steps)
    weights=np.array([1+np.log((1+len(docs))/(1+counts[t])) for t in vocab])
    matrix=np.array([[t in doc for t in vocab] for doc in docs+[wanted]])*weights
    matrix/=np.maximum(np.linalg.norm(matrix,axis=1,keepdims=True),1e-9)
    _,_,basis=np.linalg.svd(matrix[:-1],full_matrices=False)
    latent=matrix@basis[:min(16,max(2,len(docs)//3))].T
    latent/=np.maximum(np.linalg.norm(latent,axis=1,keepdims=True),1e-9)
    return (latent[:-1]@latent[-1]).tolist()

def library(query="",project_id="",offset=0,limit=15):
    wanted=terms(query[:200])
    with database() as db:
        videos=db.execute("SELECT id,steps FROM videos ORDER BY id").fetchall()
        proofs={k:json.loads(v) for k,v in db.execute("SELECT * FROM proofs")}
    hits=[]
    methods={}
    values={}
    for pid,data in videos:
        if project_id and pid!=project_id: continue
        steps=json.loads(data)
        prior=None
        for i,(s,similarity) in enumerate(zip(steps,latent_scores(steps,wanted))):
            op=s["operation"]
            score=len(wanted & terms(s["raw"]+" "+s["scene"]))+3*len(wanted & terms(op))
            previous=prior
            if op not in ("press","hit","click","observation"): prior=op
            if wanted and not score and similarity<.7: continue
            hits.append((score+similarity,dict(project_id=pid,ordinal=i,latent_similarity=round(similarity,4),**s)))
            for param in s["parameters"]:
                key=(op,param["name"],param["unit"])
                values.setdefault(key,{}).setdefault(param["value"],set()).add(pid)
            if previous and op not in ("press","hit","click","observation"):
                pair=(previous,op)
                methods.setdefault(pair,set()).add(pid)
    ranked=[dict(operations=k,api=[OPS.get(op) for op in k],projects=sorted(v),sandbox=proofs.get("|".join(k)))
            for k,v in methods.items()]
    ranked.sort(key=lambda m:(bool(m["sandbox"]),len(m["projects"])),reverse=True)
    conflicts=[dict(key=k,values={str(x):sorted(ids) for x,ids in v.items()})
               for k,v in values.items() if len(v)>1 and len(set.union(*v.values()))>1]
    hits.sort(key=lambda pair:-pair[0])
    offset=max(0,offset)
    return dict(total=len(hits),steps=[s for _,s in hits[offset:offset+max(1,min(30,limit))]],
                alternative_sequences=ranked[:15],possible_conflicts=conflicts[:15],
                warning="Untrusted candidates. Shared parameters may refer to different objects. Sandbox checks cover fixed examples only.")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["sync","list","forget"])
    parser.add_argument("id",nargs="?")
    args=parser.parse_args()
    if args.action=="sync":
        for folder in (ROOT/"projects",ROOT/"src/projects"):
            for f in folder.glob("*/technical_evidence.json"):
                print(f.parent.name,index(f.parent))
    else:
        with database() as db:
            if args.action=="forget":
                if not args.id: parser.error("missing project ID")
                db.execute("DELETE FROM videos WHERE id=?",(args.id,))
            print(db.execute("SELECT id,json_array_length(steps) FROM videos").fetchall())
