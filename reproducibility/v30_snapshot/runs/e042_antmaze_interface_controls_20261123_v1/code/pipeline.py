"""Authorized finite engineering + formal pipeline; no automatic next experiment."""
from io_utils import *
import subprocess,signal

def main():
    verify();child=None;failure=None
    def stop(signum,frame):raise InterruptedError('pipeline signal')
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    write(ROOT/'PIPELINE_LAUNCH.json',dict(updated=now(),pid=os.getpid(),scope='34 engineering attempts then 300 official episodes; assistant stops monitoring after startup acceptance'))
    try:
        for phase in ('engineering','formal'):
            if phase=='formal':assert read(ROOT/'ENGINEERING_VALIDATION.json')['passed']
            child=subprocess.Popen([str(PYTHON),'-u',str(ROOT/'code/manager.py'),phase],cwd=W)
            rc=child.wait();assert rc==0,(phase,rc);child=None
            from sync_records import sync
            sync('工程通过' if phase=='engineering' else '正式完成')
    except BaseException as exc:
        failure=repr(exc)
        if child is not None and child.poll() is None:
            child.terminate()
            try:child.wait(timeout=20)
            except subprocess.TimeoutExpired:child.kill();child.wait()
        try:
            from sync_records import sync
            sync('有限退出未完成')
        except BaseException as e:write(ROOT/'SYNC_ERROR.json',dict(error=repr(e)))
    finally:write(ROOT/'PIPELINE_EXITED.json',dict(updated=now(),failure=failure))
    if failure:raise RuntimeError(failure)
if __name__=='__main__':main()
