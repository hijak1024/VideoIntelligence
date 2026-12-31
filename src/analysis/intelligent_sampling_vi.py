"""Deterministic CPU sampling. Similarity is visual evidence, never semantic identity."""
import hashlib
import io
import math
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

PROFILES={
    "general":dict(min_gap=4.,max_gap=12.,novelty=13.,cut=38.,hist_cut=.32,cluster=6.,refine_fraction=.15,compensate=True),
    "instructional":dict(min_gap=2.,max_gap=6.,novelty=7.,cut=32.,hist_cut=.25,cluster=4.,refine_fraction=.25,compensate=True),
    "spatial":dict(min_gap=1.,max_gap=4.,novelty=5.,cut=35.,hist_cut=.30,cluster=3.,refine_fraction=.20,compensate=False),
}

def features(path):
    raw=Path(path).read_bytes()
    with Image.open(io.BytesIO(raw)) as im:
        rgb=np.asarray(ImageOps.exif_transpose(im).convert("RGB").resize((64,64),Image.Resampling.BILINEAR),dtype=np.float32)
    gray=rgb.mean(2)
    hist=np.concatenate([np.bincount((rgb[:,:,c]/16).astype(int).ravel(),minlength=16)/4096 for c in range(3)])
    return dict(rgb=rgb,gray=gray,hist=hist,sha256=hashlib.sha256(raw).hexdigest())

def compare(a,b,compensate=True):
    """Bounded phase-correlation translation hypothesis and overlap residual."""
    raw=float(np.abs(a["rgb"]-b["rgb"]).mean())
    h=float(np.abs(a["hist"]-b["hist"]).sum()/6)
    diff=np.abs(a["rgb"]-b["rgb"])
    local=float(diff.reshape(8,8,8,8,3).mean(axis=(1,3,4)).max())
    aligned_local=local
    aligned=raw; shift=[0,0]; response=0.; accepted=False
    x,y=a["gray"],b["gray"]
    if compensate and raw>3 and min(x.std(),y.std())>8:
        # FFT without external CV packages. Window suppresses border artifacts.
        w=np.outer(np.hanning(64),np.hanning(64))
        cross=np.fft.fft2((x-x.mean())*w)*np.conj(np.fft.fft2((y-y.mean())*w))
        cross/=np.maximum(np.abs(cross),1e-9)
        corr=np.abs(np.fft.ifft2(cross))
        dy,dx=map(int,np.unravel_index(np.argmax(corr),corr.shape))
        dy=dy if dy<=32 else dy-64;dx=dx if dx<=32 else dx-64
        response=float(corr.max())
        if 0<max(abs(dy),abs(dx))<=16 and response>=.12:
            ays=slice(max(dy,0),min(64,64+dy));bys=slice(max(-dy,0),min(64,64-dy))
            axs=slice(max(dx,0),min(64,64+dx));bxs=slice(max(-dx,0),min(64,64-dx))
            diff_overlap=np.abs(a["rgb"][ays,axs]-b["rgb"][bys,bxs])
            residual=float(diff_overlap.mean())
            if residual<raw*.60 and residual<12:
                aligned=residual;shift=[dy,dx];accepted=True
                # Score residual local changes despite an accepted translation.
                hh,ww,_=diff_overlap.shape
                aligned_local=float(diff_overlap[:hh//8*8,:ww//8*8].reshape(hh//8,8,ww//8,8,3).mean(axis=(1,3,4)).max())
    score=max(aligned,h*45,aligned_local*.28)
    return dict(raw=round(raw,4),residual=round(aligned,4),hist=round(h,4),local=round(local,4),local_residual=round(aligned_local,4),
                novelty=round(score,4),translation=shift,translation_response=round(response,4),translation_accepted=accepted)

def build_plan(samples,profile="general",max_gap=None):
    cfg=dict(PROFILES[profile])
    if max_gap is not None:cfg["max_gap"]=float(max_gap)
    if not math.isfinite(cfg["max_gap"]) or cfg["max_gap"]<=0:raise ValueError("Invalid max gap")
    cfg["min_gap"]=min(cfg["min_gap"],cfg["max_gap"])
    if not samples:raise ValueError("No samples")
    times=[float(s["time"]) for s in samples]
    if any(not math.isfinite(t) or t<0 for t in times) or any(b<a for a,b in zip(times,times[1:])):raise ValueError("Invalid sample timestamps")
    # 64x64 features remain in memory for this pass only, not full-resolution images.
    fs=[features(s["image"]) for s in samples]
    n=len(fs); rows=[]; mandatory={0:{"first"},n-1:{"last"}}
    def retain(i,reason):mandatory.setdefault(i,set()).add(reason)
    for i,s in enumerate(samples):
        m=compare(fs[i-1],fs[i],cfg["compensate"]) if i else dict(raw=0,residual=0,hist=0,local=0,local_residual=0,novelty=0,translation=[0,0],translation_response=0,translation_accepted=False)
        # A detector flag alone is not a cut; retain corroborated discontinuities.
        cut=(m["residual"]>=cfg["cut"] and m["hist"]>=cfg["hist_cut"])
        candidate=bool(s.get("scene_change_candidate"))
        corroborated=candidate and m["residual"]>=cfg["cut"]*.8 and m["hist"]>=cfg["hist_cut"]*.65
        if i and (cut or corroborated):
            retain(i,"scene_transition");retain(i-1,"before_transition")
        # Instructional and spatial modes retain independently tagged scene candidates.
        if candidate and profile!="general":retain(i,"source_scene_candidate")
        elif candidate and m["local_residual"]>=35:retain(i,"source_candidate_local_change")
        rows.append(dict(index=i,frame=s["frame"],time=times[i],image=str(s["image"]),sha256=fs[i]["sha256"],
                         scene_candidate=candidate,scene_transition=bool(cut or corroborated),change=m))
    # A-B-A excursion: retain the short middle event, not merely endpoints.
    for i in range(1,n-1):
        if times[i+1]-times[i-1]<=3 and rows[i]["change"]["novelty"]>=cfg["novelty"] and rows[i+1]["change"]["novelty"]>=cfg["novelty"]:
            back=compare(fs[i-1],fs[i+1],cfg["compensate"])
            if back["novelty"]<=cfg["cluster"] and (not rows[i]["change"]["translation_accepted"] or rows[i]["change"]["local_residual"]>=35):
                retain(i,"short_excursion")
    selected=[];scene=0;recent=[]
    for i,row in enumerate(rows):
        if row["scene_transition"]:scene+=1;recent=[]
        row["scene"]=scene
        why=set(mandatory.get(i,()))
        if selected:
            last=selected[-1]; elapsed=times[i]-times[last]
            if elapsed>=cfg["max_gap"] or (i+1<n and elapsed>0 and times[i+1]-times[last]>cfg["max_gap"]):why.add("coverage_deadline")
            if elapsed>=cfg["min_gap"]:
                m=compare(fs[last],fs[i],cfg["compensate"])
                if m["novelty"]>=cfg["novelty"]:why.add("representative_novelty")
            # High local UI change can be significant even under small global change.
            if profile=="instructional" and elapsed>=.5 and row["change"]["local_residual"]>=35:
                why.add("local_detail_change")
            if profile=="spatial" and elapsed>=.25 and row["change"]["raw"]>=14:why.add("view_change")
        if why:
            selected.append(i);recent.append(i);row["reasons"]=sorted(why);row["cluster_representative"]=i
        else:
            # Bounded local clustering; no copying model descriptions to unobserved frames.
            peers=[j for j in recent[-8:] if times[i]-times[j]<=cfg["max_gap"]]
            scores=[(compare(fs[j],fs[i],cfg["compensate"])["novelty"],j) for j in peers]
            nearest=min(scores,default=(float("inf"),None))
            row["cluster_representative"]=nearest[1] if nearest[0]<=cfg["cluster"] else None
            row["reasons"]=[]
    return dict(schema="vi-intelligent-plan/1",profile=profile,settings=cfg,rows=rows,coarse=selected,
                coverage=coverage(rows,selected),note="Visual heuristics; source flags, translations and clusters are not semantic or calibrated camera evidence.")

def coverage(rows,indices):
    ids=sorted(set(indices)); times=[rows[i]["time"] for i in ids]; all_times=[r["time"] for r in rows]
    gaps=[b-a for a,b in zip(times,times[1:])]
    return dict(total_samples=len(rows),selected=len(ids),reduction=round(1-len(ids)/len(rows),5),
        max_selected_gap=max(gaps,default=0),max_source_gap=max((b-a for a,b in zip(all_times,all_times[1:])),default=0),
        selected_scene_candidates=sum(rows[i]["scene_candidate"] for i in ids),
        total_scene_candidates=sum(r["scene_candidate"] for r in rows),
        translation_hypotheses=sum(r["change"]["translation_accepted"] for r in rows),
        clustered_unselected=sum(r["cluster_representative"] is not None and r["index"] not in ids for r in rows),
        selection_reasons=dict(Counter(reason for i in ids for reason in rows[i]["reasons"])))

def refinement(plan,observations,limit=None):
    """One deterministic refinement candidate per uncertain/inconsistent interval."""
    rows=plan["rows"]; coarse=plan["coarse"];cfg=plan["settings"]
    cap=math.ceil(len(coarse)*cfg["refine_fraction"]) if limit is None else max(0,int(limit))
    candidates=[]
    def terms(d):
        return {x.casefold().strip() for k in ("visible_objects","visible_actions","visible_text","software_interface") for x in d.get(k,[]) if x.strip()}
    for a,b in zip(coarse,coarse[1:]):
        if b-a<2:continue
        da,db=observations[a],observations[b]
        aa,bb=terms(da),terms(db)
        discord=1-len(aa&bb)/len(aa|bb) if aa and bb else 0
        uncertain=bool(da.get("uncertainties") or db.get("uncertainties"))
        if not uncertain and discord<.65:continue
        mid=(rows[a]["time"]+rows[b]["time"])/2
        candidates_here=range(a+1,b)
        j=max(candidates_here,key=lambda i:(int(rows[i]["scene_candidate"]),rows[i]["change"]["novelty"],-abs(rows[i]["time"]-mid),-i))
        candidates.append(dict(index=j,reason="uncertainty" if uncertain else "neighbor_disagreement",
                               anchors=[a,b],priority=round(float(uncertain)+discord+min(rows[j]["change"]["novelty"]/100,1),4)))
    return sorted(candidates,key=lambda r:(-r["priority"],r["index"]))[:cap]
