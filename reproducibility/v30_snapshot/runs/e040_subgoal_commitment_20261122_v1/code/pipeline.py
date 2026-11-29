"""Authorized finite engineering -> formal pipeline; no next experiment."""
from io_utils import *
import subprocess,signal

def main():
 verify()
 for filename in ('DESIGN_REVIEW_CLOSURE.json','IMPLEMENTATION_REVIEW.json','CPU_VALIDATION.json'):
  assert read(ROOT/filename)['passed'],filename
 from sync_records import sync
 write(ROOT/'PIPELINE_LAUNCH.json',dict(updated=now(),pid=os.getpid(),scope='engineering then 450 finite formal episodes; no additional stage'))
 failure=None;child=None
 def stop(signum,frame):raise InterruptedError(f'pipeline signal {signum}')
 signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
 try:
  for phase in ('engineering','formal'):
   if (ROOT/'STOP').exists():raise InterruptedError('STOP')
   if phase=='formal':assert read(ROOT/'ENGINEERING_VALIDATION.json')['passed']
   child=subprocess.Popen([str(PYTHON),'-u',str(ROOT/'code/manager.py'),phase],cwd=W)
   if phase=='formal':sync('正式派发')
   rc=child.wait();assert rc==0,(phase,rc);child=None
   if phase=='engineering':assert read(ROOT/'ENGINEERING_VALIDATION.json')['passed'];sync('工程通过')
   else:assert read(ROOT/'RESULTS.json')['complete'];sync('正式完成')
 except BaseException as exc:
  failure=repr(exc)
  if child is not None and child.poll() is None:
   child.terminate()
   try:child.wait(timeout=30)
   except subprocess.TimeoutExpired:child.kill();child.wait()
  try:sync('有限退出未完成')
  except BaseException as exc:write(ROOT/'SYNC_ERROR.json',dict(updated=now(),error=repr(exc)))
 finally:write(ROOT/'PIPELINE_EXITED.json',dict(updated=now(),failure=failure))
 if failure:raise RuntimeError(failure)
if __name__=='__main__':main()
