"""CPU benchmark with known synthetic event frames. No model or media downloads."""
import argparse,json,sys,tempfile,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/"src/analysis")]
from intelligent_sampling_vi import build_plan,PROFILES
from semantic_analyzer import adaptive_fingerprint,adaptive_difference
from semantic_progress import decide

def benchmark(n=2566):
    with tempfile.TemporaryDirectory() as d:
        p=Path(d);rng=np.random.default_rng(91);samples=[];events=[];cuts=[]
        # Four textured backgrounds with different color distributions;
        # periodic in-plane shifts and brief marked foreground changes.
        bases=[np.clip(rng.normal(mu,28,(64,64,3)),0,255).astype("uint8") for mu in (45,100,155,210)]
        for i in range(n):
            scene=(i//160)%4;dx=(i%13)-6;dy=(i%7)-3
            frame=Image.fromarray(np.roll(bases[scene],(dy,dx),axis=(0,1)))
            if i%101==50:
                ImageDraw.Draw(frame).rectangle((22,22,42,42),fill=(255,0,0));events.append(i)
            if i and i%160==0:cuts.append(i)
            dest=p/f"{i}.png";frame.save(dest)
            samples.append(dict(image=str(dest),frame=i,time=round(i*.78,3),scene_change_candidate=bool(i in cuts or i in events)))
        start=time.perf_counter();previous=None;last=-10000;selected=[]
        for i,s in enumerate(samples):
            current=adaptive_fingerprint(s["image"]);delta=adaptive_difference(current,previous) if previous is not None else 255
            if not decide(i,samples,delta,last,3,12,True):
                selected.append(i);previous=current;last=s["time"]
        def summary(ids,elapsed):
            ids=set(ids)
            return dict(selected=len(ids),reduction_vs_all=round(1-len(ids)/n,4),seconds=round(elapsed,3),
                        marked_short_event_frames_selected=sum(i in ids for i in events),marked_short_events=len(events),
                        cut_entry_frames_selected=sum(i in ids for i in cuts),cut_entries=len(cuts))
        result={"synthetic_samples":n,"v2_adaptive":summary(selected,time.perf_counter()-start),"profiles":{}}
        for profile in PROFILES:
            start=time.perf_counter();plan=build_plan(samples,profile);elapsed=time.perf_counter()-start
            result["profiles"][profile]=dict(summary(plan["coarse"],elapsed),coverage=plan["coverage"],
                reduction_vs_v2=round(1-len(plan["coarse"])/len(selected),4))
        result["limitation"]="Synthetic exact-index selection only, not semantic accuracy or real-world GPU savings. Refinement not included."
        return result

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--samples",type=int,default=2566);a=p.parse_args()
    if a.samples<2:raise ValueError("Need at least two samples")
    print(json.dumps(benchmark(a.samples),indent=2))
