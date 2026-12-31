"""Cooperative GPU lease among VideoIntelligence processes; advisory for other apps."""
import contextlib, os, subprocess, time
from pathlib import Path

def budget():
    import psutil
    idle=100-psutil.cpu_percent(.15)
    workers=min(3,max(1,int(idle*(os.cpu_count() or 1)/500)),
                max(1,int(psutil.virtual_memory().available/2**31)))
    try:
        free,busy=map(int,subprocess.check_output(
            ["nvidia-smi","--query-gpu=memory.free,utilization.gpu","--format=csv,noheader,nounits"],
            timeout=4,text=True).splitlines()[0].split(","))
    except (OSError,ValueError,IndexError,subprocess.SubprocessError):
        free,busy=None,None
    return dict(workers=workers,idle_cpu=idle,free_mib=free,gpu_busy=busy)

@contextlib.contextmanager
def lease(timeout=600,lock_path=None):
    path=Path(lock_path or Path(__file__).parent/"cache"/"gpu.lock")
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("a+b") as f:
        f.seek(0,2)
        if not f.tell(): f.write(b"0"); f.flush()
        deadline=time.monotonic()+timeout
        while True:
            f.seek(0)
            try:
                if os.name=="nt":
                    import msvcrt
                    msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
                else:
                    import fcntl
                    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic()>=deadline: raise TimeoutError("GPU lease timed out; another cooperating analysis may be active")
                time.sleep(min(.5,max(0,deadline-time.monotonic())))
        try:
            for _ in range(5):
                info=budget()
                if (info["gpu_busy"] or 0)<90: break
                time.sleep(1)
            yield info
        finally:
            f.seek(0)
            if os.name=="nt": msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
            else: fcntl.flock(f,fcntl.LOCK_UN)
