import json,sys,tempfile,unittest,contextlib,io
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/"src/analysis")]
from intelligent_sampling_vi import build_plan, compare, features, refinement
import recover_intelligent_vi as recovery
import semantic_backend as backend
from pipeline_checkpoint import digest

def image(p,color):
    Image.new("RGB",(64,64),color).save(p);return p
def sample(path,i,t=None,flag=False):
    return dict(image=str(path),frame=i,time=i if t is None else t,scene_change_candidate=flag)
def description(label="object",uncertain=False):
    d={k:[] if v["type"]=="array" else "fixture" for k,v in backend.SCHEMA["properties"].items()}
    d["visible_objects"]=[label];d["uncertainties"]=["unclear"] if uncertain else []
    return d

class SamplingTests(unittest.TestCase):
    def test_static_and_deadlines(self):
        with tempfile.TemporaryDirectory() as d:
            f=image(Path(d)/"a.png","blue")
            plan=build_plan([sample(f,i) for i in range(37)])
            self.assertEqual(plan["coarse"],[0,12,24,36])
            self.assertEqual(plan["coverage"]["clustered_unselected"],33)
            self.assertEqual(plan["coverage"]["max_selected_gap"],12)
    def test_short_event_and_transition(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);a=image(p/"a.png","gray");b=image(p/"b.png","black")
            # Local detail event, not a hard histogram cut.
            im=Image.open(a).copy();ImageDraw.Draw(im).rectangle((0,0,20,20),fill="white");im.save(p/"event.png")
            plan=build_plan([sample(a,0,0),sample(p/"event.png",1,.5),sample(a,2,1),sample(b,3,2)])
            self.assertIn(1,plan["coarse"])
            self.assertIn("short_excursion",plan["rows"][1]["reasons"])
            self.assertIn("scene_transition",plan["rows"][3]["reasons"])
    def test_translation(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);a=np.random.default_rng(9).integers(0,256,(64,64,3),dtype=np.uint8)
            Image.fromarray(a).save(p/"a.png");Image.fromarray(np.roll(a,4,axis=1)).save(p/"b.png")
            m=compare(features(p/"a.png"),features(p/"b.png"));self.assertTrue(m["translation_accepted"]);self.assertLess(m["residual"],1)
            self.assertFalse(compare(features(p/"a.png"),features(p/"b.png"),False)["translation_accepted"])
    def test_profiles_and_refinement(self):
        with tempfile.TemporaryDirectory() as d:
            f=image(Path(d)/"a.png","red");samples=[sample(f,i,flag=i==1) for i in range(25)]
            g=build_plan(samples);s=build_plan(samples,"spatial")
            self.assertGreater(len(s["coarse"]),len(g["coarse"]));self.assertIn(1,s["coarse"])
            obs={i:description(uncertain=True) for i in g["coarse"]}
            r=refinement(g,obs,1);self.assertEqual(len(r),1);self.assertNotIn(r[0]["index"],g["coarse"])
            self.assertEqual(refinement(g,obs,0),[])
    def test_source_order(self):
        with tempfile.TemporaryDirectory() as d:
            f=image(Path(d)/"a.png","red")
            with self.assertRaises(ValueError):build_plan([sample(f,1),sample(f,0)])

class RecoveryTests(unittest.TestCase):
    def fixture(self,p):
        source=p/"projects"/"p";source.mkdir(parents=True);samples=[]
        for i in range(9):
            f=image(source/f"{i}.png",(i*8,30,50));samples.append(sample(f,i))
        v=source/"visual_evidence.json";v.write_text(json.dumps(dict(project_id="p",sampled_frames=samples)))
        (source/"pipeline_state.json").write_text(json.dumps({"stage_records":{"visual":{"outputs":{"visual_evidence.json":digest(v)}}}}))
        prior=p/"benchmarks"/"v2";cache=prior/"cache"/"semantic_v3";cache.mkdir(parents=True)
        (prior/"recovery_metadata.json").write_text(json.dumps(dict(schema_version=2,visual_sha256=digest(v),project_id="p")))
        (prior/"semantic_model.json").write_text(json.dumps(dict(model=backend.MODEL,digest="pin")))
        (cache/(backend.cache_key(Path(samples[-1]["image"]).read_bytes())+".json")).write_text(json.dumps(dict(description(),_model_digest="pin")))
        return source,prior,samples
    def test_cache_first_budget_resume_and_isolation(self):
        with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()):
            p=Path(d);source,prior,samples=self.fixture(p);out=p/"benchmarks"/"v3"
            old={str(x):digest(x) for root in (source,prior) for x in root.rglob("*") if x.is_file()}
            # Resolve root for output checks but keep installed code signature available.
            with patch.object(recovery,"ROOT",p),patch.object(recovery,"code_id",return_value="test"),patch.object(recovery,"lease",return_value=contextlib.nullcontext()),patch("ollama_local.http") as http:
                a=recovery.recover(source,out,max_gap=4,refine_limit=0,reuse=prior,plan_only=True)
                self.assertEqual(a["cached_unprocessed"],1);http.assert_not_called()
                b=recovery.recover(source,out,max_gap=4,refine_limit=0,reuse=prior,cache_only=True)
                self.assertEqual(b["completed_observations"],1);self.assertEqual(b["status"],"paused");http.assert_not_called()
                calls=[]
                def infer(path):
                    backend.SESSION.before_attempt();calls.append(Path(path).name);return dict(description(),_model_digest="pin"),False
                with patch.object(backend,"describe",side_effect=infer):
                    c=recovery.recover(source,out,max_gap=4,refine_limit=0,reuse=prior,max_calls=1)
                    self.assertEqual(c["new_requests_this_run"],1);self.assertEqual(c["status"],"paused")
                    e=recovery.recover(source,out,max_gap=4,refine_limit=0,reuse=prior,max_calls=20)
                    self.assertEqual(e["status"],"completed")
                    self.assertEqual(len(calls),len(set(calls)))
                    self.assertNotIn("8.png",calls)
                report=recovery.read(out/"temporal_observations_v3.json")
                self.assertEqual(report["status"],"completed");self.assertTrue(report["term_index"])
                self.assertEqual(recovery.read(out/"reference_candidates_v3.json")["schema"],"vi-reference-candidates/1")
                http.assert_not_called()
                with self.assertRaises(ValueError):recovery.recover(source,prior,reuse=prior,plan_only=True)
                self.assertEqual(old,{str(x):digest(x) for root in (source,prior) for x in root.rglob("*") if x.is_file()})
                Path(samples[0]["image"]).write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError,"Sample bytes changed"):recovery.recover(source,out,max_gap=4,refine_limit=0,reuse=prior,plan_only=True)
    def test_supplemental_cache(self):
        with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()):
            p=Path(d);source,prior,samples=self.fixture(p);out=p/"benchmarks"/"v3"
            c=prior/"cache"/"semantic_v3"/(backend.cache_key(Path(samples[1]["image"]).read_bytes())+".json")
            c.write_text(json.dumps(dict(description(),_model_digest="pin")))
            with patch.object(recovery,"ROOT",p),patch.object(recovery,"code_id",return_value="test"),patch("ollama_local.http") as http:
                a=recovery.recover(source,out,max_gap=4,refine_limit=0,reuse=prior,plan_only=True)
                self.assertEqual(a["supplemental_cache_candidates"],1)
                b=recovery.recover(source,out,max_gap=4,refine_limit=0,reuse=prior,cache_only=True)
                self.assertEqual(b["completed_observations"],2);http.assert_not_called()
                report=recovery.read(out/"temporal_observations_v3.json")
                self.assertIn("supplemental_cache",[x["phase"] for x in report["observations"]])
    def test_refinement_restart(self):
        with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()):
            p=Path(d);source,prior,samples=self.fixture(p);out=p/"benchmarks"/"v3"
            with patch.object(recovery,"ROOT",p),patch.object(recovery,"code_id",return_value="test"),patch.object(recovery,"lease",return_value=contextlib.nullcontext()):
                calls=[]
                def infer(path):
                    backend.SESSION.before_attempt();calls.append(Path(path).name);return dict(description(uncertain=True),_model_digest="pin"),False
                with patch.object(backend,"describe",side_effect=infer):
                    a=recovery.recover(source,out,max_gap=4,refine_limit=1,reuse=prior,max_calls=2)
                    self.assertEqual(a["status"],"paused");self.assertEqual(a["phase"],"refinement");self.assertEqual(a["refinement_selected"],1)
                    b=recovery.recover(source,out,max_gap=4,refine_limit=1,reuse=prior,max_calls=1)
                    self.assertEqual(b["status"],"completed");self.assertEqual(b["new_requests_this_run"],1)
                    c=recovery.recover(source,out,max_gap=4,refine_limit=1,reuse=prior,cache_only=True)
                    self.assertEqual(c["status"],"completed");self.assertEqual(c["new_requests_this_run"],0)
                self.assertEqual(len(calls),len(set(calls)))
    def test_invalid_and_mismatched_cache(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);f=image(p/"a.png","red");c=p/(backend.cache_key(f.read_bytes())+".json")
            c.write_text("{}");self.assertIsNone(recovery.exact_cache(f,[("test",p)]))
            c.write_text(json.dumps(dict(description(),_model_digest="wrong")))
            self.assertIsNone(recovery.exact_cache(f,[("test",p)],"right"))
            c.write_text(json.dumps(description()))
            self.assertEqual(recovery.exact_cache(f,[("test",p)],"right")[0]["_cache_provenance"],"legacy_tag_only")

if __name__=="__main__":unittest.main(verbosity=2)
