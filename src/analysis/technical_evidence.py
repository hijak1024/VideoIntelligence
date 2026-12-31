"""Bounded, source-linked context for agents; does not infer verified actions."""
import argparse
import json
from collections import Counter
from pathlib import Path

def build(fused,ocr,spatial,temporal):
    counts=Counter()
    for frame in ocr["observations"]:
        counts.update(set(d["text"].strip() for d in frame.get("detections",[]) if (d.get("confidence") or 0)>=.85 and d["text"].strip()))
    return {
        "schema_version":"1","project_id":fused["project_id"],
        "duration_seconds":fused["duration_seconds"],
        "coverage":{**fused["coverage"],"ocr_observations":len(ocr["observations"]),"ocr_failures":ocr["failures"],
                    "spatial_change_candidates":len(spatial["events"]),"ocr_transitions":len(temporal["events"])},
        "audio_status":fused["audio"]["status"],
        "recurring_ocr_candidates":[{"text":s[:160],"frames":n} for s,n in counts.most_common(60)],
        "timeline":[{"start":e["start"],"end":e["end"],"scene":e["scene"][:500],
                     "workflow_candidates":[s[:180] for s in e["possible_workflow"][:8]],
                     "uncertainties":[s[:180] for s in e["uncertainties"][:4]],
                     "image_motion":e.get("measured_image_motion"),"evidence_type":"unverified_model_observation"}
                    for e in fused["timeline"]],
        "speech_segments":fused["audio"]["segments"],
        "change_candidates":spatial["events"],
        "limitations":["All text, speech, and semantic claims require verification.",
                       "Candidate changes do not establish actions, settings, or causation.",
                       "Use timestamped native frames and crops for verification.",
                       "Timeline coverage is sampled; unsampled changes may be missed."],
        "evidence_files":["fused_evidence.json","ocr_evidence.json","temporal_ocr.json","spatial_ocr.json","audio_evidence.json"]
    }

def main(folder):
    p=Path(folder)
    def read(n): return json.loads((p/n).read_text(encoding="utf-8-sig"))
    data=build(read("fused_evidence.json"),read("ocr_evidence.json"),read("spatial_ocr.json"),read("temporal_ocr.json"))
    tmp=p/"technical_evidence.tmp"; tmp.write_text(json.dumps(data,ensure_ascii=False,separators=(",",":")),encoding="utf-8")
    tmp.replace(p/"technical_evidence.json")
    print(json.dumps({"timeline":len(data["timeline"]),"changes":len(data["change_candidates"]),"ocr_labels":len(data["recurring_ocr_candidates"])}))
if __name__=="__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("project"); main(parser.parse_args().project)
