from pathlib import Path
import json, tempfile, shutil, subprocess, time, os, sys
from benchmark_vi import root, base, read

def run():
    folder=Path(tempfile.mkdtemp(dir=root/"benchmarks",prefix="ocr-bounded-"))
    for name in ("visual","fused"):
        shutil.copy2(base/(name+"_evidence.json"),folder)
    env=dict(os.environ,VI_TEST_CACHE=str(folder/"cache"))
    start=time.perf_counter()
    with (folder/"log.txt").open("w") as log:
        subprocess.run([sys.executable,str(root/"src/analysis/ocr_analyzer.py"),str(folder)],
                       check=True,env=env,stdout=log,stderr=subprocess.STDOUT)
    elapsed=time.perf_counter()-start
    report=read(folder,"ocr")
    def evidence(p):
        return [(x["timestamp"],x["detections"]) for x in read(p,"ocr")["observations"]]
    result=dict(seconds=round(elapsed,3),hits=report["cache_hits"],workers=report["resources"]["workers"],
                frames=len(report["observations"]),identical=evidence(base)==evidence(folder))
    print(result)
    (folder/"result.json").write_text(json.dumps(result,indent=2))
    assert result["identical"] and not result["hits"]
if __name__=="__main__": run()
