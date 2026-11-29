"""Launch formal once after reused engineering acceptance; never rerun engineering."""
from io_utils import *
import subprocess,signal

def main():
 verify();assert read(ROOT/'ENGINEERING_VALIDATION.json')['passed']
 assert not (ROOT/'FORMAL_STARTED.json').exists()
 from sync_records import sync
 child=None;failure=None
 def stop(signum,frame):raise InterruptedError('formal controller signal')
 signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
 write(ROOT/'FORMAL_CONTROLLER_STARTED.json',dict(updated=now(),pid=os.getpid(),reuse='1721 engineering steps; validator-only v1.1 fix',unchanged_deadline=read(ROOT/'CONFIG.json')['deadline_epoch']))
 try:
  sync('工程通过_v1.1验收修复')
  child=subprocess.Popen([str(PYTHON),'-u',str(ROOT/'code/manager.py'),'formal'],cwd=W)
  sync('正式派发')
  rc=child.wait();assert rc==0,rc;child=None
  assert read(ROOT/'RESULTS.json')['complete'];sync('正式完成')
 except BaseException as exc:
  failure=repr(exc)
  if child is not None and child.poll() is None:
   child.terminate()
   try:child.wait(timeout=30)
   except subprocess.TimeoutExpired:child.kill();child.wait()
  try:sync('有限退出未完成')
  except BaseException as x:write(ROOT/'FORMAL_SYNC_ERROR.json',dict(error=repr(x)))
 finally:write(ROOT/'FORMAL_CONTROLLER_EXITED.json',dict(updated=now(),failure=failure))
 if failure:raise RuntimeError(failure)
if __name__=='__main__':main()
