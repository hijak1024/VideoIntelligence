import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"src/analysis")]
from pipeline_checkpoint import Checkpoint, project_for, source_fingerprint, project_lock
from sampling import timestamps_for
from spatial_ocr import solve
from technical_evidence import build

class Tests(unittest.TestCase):
    def test_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); output=p/"result.json"; dep=p/"input"; dep.write_text("a"); code=p/"code"; code.write_text("test")
            def work(): output.write_text('{"ok":true}'); return .1
            def validate(): return json.loads(output.read_text())["ok"]
            fp={"size":1,"mtime_ns":1,"interval":1}
            c=Checkpoint(p,fp); c.run("s",[output],work,validate,[code],[dep]); c.complete()
            self.assertEqual(c.decisions["s"],"ran")
            c=Checkpoint(p,fp); c.run("s",[output],lambda:self.fail("cache missed"),validate,[code],[dep]); c.complete()
            self.assertEqual(c.decisions["s"],"reused")
            dep.write_text("b")
            def fail(): output.write_text("partial"); raise RuntimeError("test")
            c=Checkpoint(p,fp)
            with self.assertRaises(RuntimeError): c.run("s",[output],fail,validate,[code],[dep])
            self.assertEqual(output.read_text(),'{"ok":true}')
            self.assertEqual(json.loads((p/"pipeline_state.json").read_text())["status"],"failed")
            c=Checkpoint(p,fp); c.run("s",[output],work,validate,[code],[dep]); self.assertEqual(c.decisions["s"],"ran")
    def test_project_location(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); v=p/"v.mp4"; v.write_bytes(b"x")
            canonical=project_for(p,v); self.assertEqual(canonical.parent,p/"projects")
            legacy=p/"src/projects"/canonical.name; legacy.mkdir(parents=True)
            self.assertEqual(project_for(p,v),legacy)
            canonical.mkdir(parents=True)
            with self.assertRaises(RuntimeError): project_for(p,v)
    def test_sampling(self):
        f={"timeline":[{"observation_time":0},{"observation_time":5}],"duration_seconds":6}
        v={"motion_observations":[{"time":2,"median_motion_px":4,"residual_motion_fraction":.8},{"time":2.1,"median_motion_px":5,"residual_motion_fraction":.7},{"time":4,"median_motion_px":2,"residual_motion_fraction":.5}]}
        self.assertEqual(timestamps_for(f,v,0),[0,5])
        self.assertEqual(timestamps_for(f,v,2),[0,2,4,5])
    def test_spatial(self):
        def item(text,x,y):
            return {"text":text,"confidence":.95,"normalized_box":[[x,y],[x+.1,y],[x+.1,y+.02],[x,y+.02]]}
        frames=[]
        for t,value in [(0,"10"),(5,"12")]:
            frames.append({"timestamp":t,"status":"ok","detections":[item("Height",.2,.2),item(value,.35,.2),item("10",.35,.5),item("Width",.2,.5)]})
        output=solve({"project_id":"test","observations":frames})
        self.assertEqual(len(output["events"]),1)
        e=output["events"][0]
        self.assertEqual((e["before"],e["after"],e["label_candidate"]),("10","12","Height"))
    def test_knowledge(self):
        f={"project_id":"test","duration_seconds":1,"coverage":{},"audio":{"status":"skipped_silent_audio","segments":[]},"timeline":[{"start":0,"end":1,"scene":"x","possible_workflow":["candidate"],"uncertainties":[]}]}
        o={"observations":[{"detections":[{"text":"Label","confidence":.9}]}],"failures":0}
        result=build(f,o,{"events":[]},{"events":[]})
        self.assertEqual(result["coverage"]["ocr_observations"],1)
        self.assertEqual(result["timeline"][0]["evidence_type"],"unverified_model_observation")
        self.assertEqual(result["audio_status"],"skipped_silent_audio")
    def test_lock(self):
        with tempfile.TemporaryDirectory() as d:
            with project_lock(Path(d)):
                with self.assertRaises(OSError):
                    with project_lock(Path(d)): pass

if __name__=="__main__":
    unittest.main(verbosity=2)
