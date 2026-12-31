"""Offline regressions: no real Ollama connection, no model downloads."""
import json, tempfile, unittest, sys
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"src/analysis")]
import semantic_backend as b
from semantic_progress import run_samples
from ollama_local import parse_response, structured, OllamaError
import recover_semantic_vi as recovery
from pipeline_checkpoint import digest

def packet(content,**kw):
    return json.dumps(dict(message={"content":content},done=True,**kw)).encode()
def valid():
    return {k:[] if v["type"]=="array" else "test" for k,v in b.SCHEMA["properties"].items()}

class RecoveryTests(unittest.TestCase):
    def test_envelopes(self):
        self.assertEqual(parse_response(packet('{"ok":true}'))[0],{"ok":True})
        stream=b'{"message":{"content":"{\\"ok\\":"},"done":false}\n{"message":{"content":"true}"},"done":true}\n'
        self.assertEqual(parse_response(stream)[0],{"ok":True})
        self.assertEqual(parse_response(b'{"response":"{\\"x\\":1}","done":true}',"generate")[0],{"x":1})
        for raw,category in [(b'',"empty_response"),(b'<html>',"invalid_envelope"),(packet(''),"empty_content"),
            (packet('{}',done_reason="length"),"token_limit"),(b'{"message":{"content":"{}"},"done":false}',"incomplete_stream"),
            (packet('not json'),"invalid_json")]:
            with self.subTest(category=category),self.assertRaises(OllamaError) as e:parse_response(raw)
            self.assertEqual(e.exception.category,category)
    def test_retry_budget(self):
        session=b.Session(max_calls=1)
        with patch("ollama_local.http",return_value=packet("")) as request,patch("ollama_local.time.sleep"):
            with self.assertRaises(b.InferencePaused):structured({"model":"test"},on_attempt=session.before_attempt)
            self.assertEqual(request.call_count,1)
    def test_nonretryable(self):
        with patch("ollama_local.http",side_effect=OllamaError("http_error","not found",False)) as r:
            with self.assertRaises(OllamaError):structured({"model":"test"})
            self.assertEqual(r.call_count,1)
    def test_legacy_cache_read_only(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);f=p/"image";f.write_bytes(b"data");old=p/"old";old.mkdir()
            item=old/(b.cache_key(b"data")+".json");item.write_text(json.dumps(valid()));before=item.read_bytes()
            with patch.object(b,"CACHE",p/"new"),patch.object(b,"SESSION",b.Session(cache_only=True)),patch.dict("os.environ",{"VI_READ_CACHE":str(old)}),patch("ollama_local.http") as http:
                r,hit=b.describe(f);self.assertTrue(hit);self.assertEqual(r["_cache_provenance"],"legacy_tag_only")
                f.write_bytes(b"other")
                with self.assertRaises(b.InferencePaused):b.describe(f)
                http.assert_not_called()
            self.assertEqual(item.read_bytes(),before);self.assertFalse((p/"new").exists())
    def test_inference_cache_and_digest(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);f=p/"img";f.write_bytes(b"image")
            with patch.object(b,"CACHE",p/"cache"),patch.object(b,"SESSION",b.Session(2)),patch("ollama_local.model_digest",return_value="digest"),patch("ollama_local.http",return_value=packet(json.dumps(valid()))) as http:
                result,hit=b.describe(f);self.assertFalse(hit);self.assertEqual(result["_model_digest"],"digest")
                result,hit=b.describe(f);self.assertTrue(hit);self.assertEqual(http.call_count,1)
    def test_model_pin_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);f=p/"img";f.write_bytes(b"x");pin=p/"pin.json"
            pin.write_text(json.dumps(dict(model=b.MODEL,digest="old")))
            with patch.dict("os.environ",{"VI_MODEL_PIN":str(pin)}),patch.object(b,"CACHE",p/"cache"),patch("ollama_local.model_digest",return_value="new"):
                # Initialize the session only after the environment pin is set.
                with patch.object(b,"SESSION",b.Session(2)),patch("ollama_local.structured") as generation:
                    with self.assertRaisesRegex(RuntimeError,"digest changed"):b.describe(f)
                    generation.assert_not_called()
            self.assertEqual(json.loads(pin.read_text())["digest"],"old")
    def test_pause_resume_adaptive(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);f=p/"img";f.write_bytes(b"x")
            samples=[dict(time=i,frame=i,image=str(f),scene_change_candidate=i==3) for i in range(15)]
            calls=[]
            def describe(s,path,delta):
                if len(calls)==2:raise b.InferencePaused("budget")
                calls.append(s["frame"]);return dict(status="ok",frame=s["frame"])
            args=({"sampled_frames":samples},p,"key",lambda _:0,lambda a,b:0)
            with self.assertRaises(b.InferencePaused):run_samples(*args,describe,3,6,adaptive=True)
            self.assertEqual(json.loads((p/"semantic_progress.json").read_text())["status"],"paused")
            def rest(s,path,delta):calls.append(s["frame"]);return dict(status="ok",frame=s["frame"])
            r=run_samples(*args,rest,3,6,adaptive=True)
            self.assertEqual(calls,[0,3,9,14]);self.assertEqual(len(r[0]),4)
    def test_real_image_cache_only_plan_and_complete(self):
        from PIL import Image
        import semantic_analyzer as analyzer
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);frame=p/"image.png";Image.new("RGB",(64,64),"red").save(frame)
            report=p/"visual_evidence.json";report.write_text(json.dumps(dict(source="offline",project_id="p",sampled_frames=[
                dict(image=str(frame),time=i,frame=i,scene_change_candidate=False) for i in range(8)])))
            cache=p/"cache";cache.mkdir();(cache/(b.cache_key(frame.read_bytes())+".json")).write_text(json.dumps(valid()))
            with patch.object(b,"CACHE",cache),patch("ollama_local.http") as http:
                analyzer.analyze(report,3,5,adaptive=True,cache_only=True,plan_only=True)
                plan=json.loads((p/"semantic_plan.json").read_text());self.assertEqual(plan["selected"],3);self.assertEqual(plan["cached"],3)
                analyzer.analyze(report,3,5,adaptive=True,cache_only=True)
                result=json.loads((p/"semantic_evidence.json").read_text());self.assertEqual(result["cache_hits"],3)
                self.assertEqual([v["frame"] for v in result["observations"]],[0,5,7])
                http.assert_not_called()
    def test_recovery_isolation(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);source=p/"project";source.mkdir();out=p/"benchmarks"/"trial"
            f=source/"img";f.write_bytes(b"x");v=source/"visual_evidence.json"
            v.write_text(json.dumps(dict(project_id="p",sampled_frames=[dict(image=str(f),time=0,frame=0,scene_change_candidate=False)])))
            state=source/"pipeline_state.json";state.write_text(json.dumps({"stage_records":{"visual":{"outputs":{"visual_evidence.json":digest(v)}}}}))
            before={x.name:digest(x) for x in source.iterdir()}
            with patch.object(recovery,"ROOT",p),patch.object(recovery,"run_logged") as run,patch.object(recovery,"lease") as lease:
                r=recovery.recover(source,out,all_samples=True,plan_only=True);self.assertEqual(r["status"],"planned")
                self.assertIn("--plan-only",run.call_args.args[1]);lease.assert_not_called()
                with self.assertRaisesRegex(ValueError,"settings changed"):recovery.recover(source,out,all_samples=True,plan_only=True,adaptive=True)
            self.assertEqual(before,{x.name:digest(x) for x in source.iterdir()})
            self.assertEqual(json.loads((out/"visual_evidence.json").read_text()),json.loads(v.read_text()))
if __name__=="__main__":unittest.main(verbosity=2)
