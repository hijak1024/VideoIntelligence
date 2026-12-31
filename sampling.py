"""Select bounded additional OCR samples without requiring model inference."""
import math

def timestamps_for(fused,visual,detail=0):
    base={float(x["observation_time"]) for x in fused["timeline"]}
    selected=set(base)
    # Bounded peaks with separation, not proof of physical or UI action.
    candidates=sorted(visual.get("motion_observations",[]),key=lambda x: (-x.get("residual_motion_fraction",0),-x.get("median_motion_px",0),x["time"]))
    for m in candidates:
        if len(selected)-len(base)>=detail: break
        t=float(m["time"])
        if math.isfinite(t) and 0<=t<fused["duration_seconds"] and m.get("median_motion_px",0)>0.5 and all(abs(t-s)>=0.5 for s in selected):
            selected.add(t)
    return sorted(selected)
