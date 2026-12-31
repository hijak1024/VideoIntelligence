"""Stream subprocess output to console and a durable, unique log."""
import os
import subprocess
import time
import uuid
from pathlib import Path

def run_logged(name,command,env,folder):
    folder=Path(folder); folder.mkdir(parents=True,exist_ok=True)
    path=folder/(name.replace(" ","_")+"-"+time.strftime("%Y%m%d-%H%M%S")+"-"+uuid.uuid4().hex[:8]+".log")
    print(f"\n=== {name} ===\nLog: {path}",flush=True)
    started=time.perf_counter()
    with path.open("x",encoding="utf-8") as log:
        log.write(f"Stage: {name}\n"); log.flush()
        child=None
        try:
            child=subprocess.Popen([str(x) for x in command],env=env,stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace")
            for line in child.stdout:
                log.write(line); log.flush()
                # Windows consoles can reject individual Unicode glyphs.
                try: print(line,end="",flush=True)
                except UnicodeEncodeError:
                    print(line.encode("ascii","backslashreplace").decode(),end="",flush=True)
            code=child.wait()
            if code: raise RuntimeError(f"{name} failed: exit {code}; log: {path}")
        except BaseException as exc:
            log.write(f"\n{type(exc).__name__}: {str(exc) or type(exc).__name__}\n"); log.flush()
            if child is not None and child.poll() is None:
                # Only stop our own subprocess, never an unrelated AI process.
                child.terminate()
                try: child.wait(timeout=10)
                except subprocess.TimeoutExpired: child.kill(); child.wait()
            if isinstance(exc,Exception):
                raise RuntimeError(f"{type(exc).__name__}: {exc}; log: {path}") from exc
            raise
        finally:
            if child is not None and child.stdout is not None: child.stdout.close()
        log.write(f"\nCompleted in {time.perf_counter()-started:.3f}s\n")
    return round(time.perf_counter()-started,2)
