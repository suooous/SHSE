"""Finite E040 queue; importing does not start jobs."""
from io_utils import *
import fcntl,signal,subprocess,shutil,sys,traceback

def main():
 phase=sys.argv[1];assert phase in ('engineering','formal')
 with (ROOT/'CONTROLLER.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);verify()
  for filename in ('DESIGN_REVIEW_CLOSURE.json','IMPLEMENTATION_REVIEW.json','CPU_VALIDATION.json'):
   assert read(ROOT/filename)['passed'],filename
  cfg=read(ROOT/'CONFIG.json')
  if cfg.get('start_epoch') is None:
   start=time.time();cfg.update(start_epoch=start,deadline_epoch=start+cfg['total_wall_seconds'],engineering_deadline_epoch=start+cfg['engineering_wall_seconds']);write(ROOT/'CONFIG.json',cfg)
  if phase=='formal':assert read(ROOT/'ENGINEERING_VALIDATION.json')['passed']
  keys=read(ROOT/f'{phase.upper()}_JOBS.json');jobs=read(ROOT/'JOBS.json')
  assert all(jobs[k]['phase']==phase for k in keys)
  assert not (ROOT/f'{phase.upper()}_STARTED.json').exists(),'No automatic resume/retry'
  reuse=set(read(ROOT/'ENGINEERING_REUSE.json')['keys']) if phase=='engineering' and (ROOT/'ENGINEERING_REUSE.json').exists() else set()
  assert all(k in keys and (ROOT/'done'/f'{k}.json').exists() for k in reuse)
  assert not any((ROOT/'done'/f'{k}.json').exists() or (ROOT/'errors'/f'{k}.json').exists() for k in keys if k not in reuse)
  write(ROOT/f'{phase.upper()}_STARTED.json',dict(updated=now(),pid=os.getpid(),keys=keys))
  pending=[k for k in keys if k not in reuse];active={};failure=None;last=0
  def receipt(k):
   for folder in ('done','errors'):
    p=ROOT/folder/f'{k}.json'
    if p.exists():return read(p)
   return None
  def cap(k):return int(jobs[k].get('limit',jobs[k].get('stop_at',60) if jobs[k].get('stop_gate') else 350))+5
  def used():return sum(int(r['steps'])+int(r.get('initialization_steps',5)) for p in (ROOT/'attempts').glob('*/*/result.json') for r in [read(p)])
  def reserved(extra=None):return used()+sum(cap(k) for k in active if not any((ROOT/'attempts'/k).glob('*/result.json')))+(cap(extra) if extra else 0)
  def status(state):
   value=dict(updated=now(),state=state,phase=phase,manager_pid=os.getpid(),pending=len(pending),active={k:dict(pid=v['p'].pid,gpu=jobs[k]['gpu']) for k,v in active.items()},completed=sum((ROOT/'done'/f'{k}.json').exists() for k in keys),planned=len(keys),physical_steps=used(),reserved_physical_steps=reserved(),storage_gib=storage()/2**30,failure=failure,deadline_epoch=cfg['deadline_epoch'])
   write(ROOT/'STATUS.json',value)
   with (ROOT/'STATUS_HISTORY.jsonl').open('a') as f:f.write(json.dumps(clean(value))+'\n')
  def guard():
   if (ROOT/'STOP').exists():raise InterruptedError('STOP')
   limit=cfg['deadline_epoch'] if phase=='formal' else min(cfg['deadline_epoch'],cfg['engineering_deadline_epoch'])
   if time.time()>limit:raise TimeoutError('fixed deadline')
   assert storage()<=cfg['max_storage_gib']*2**30,'storage cap'
   assert shutil.disk_usage(ROOT).free>=cfg['reserve_gib']*2**30,'disk reserve'
   assert reserved()<=cfg['total_physical_steps_cap' if phase=='formal' else 'engineering_steps_cap'],'reserved interaction cap'
   for k,v in active.items():
    assert time.time()-v['start']<=cfg['worker_timeout_seconds'],('worker timeout',k)
    if time.time()-v['start']>cfg.get('first_event_seconds',900):
     pp=ROOT/'progress'/f'{k}.json'
     assert pp.exists() and time.time()-pp.stat().st_mtime<=cfg.get('first_event_seconds',900),('stale progress',k)
  def stop(signum,frame):raise InterruptedError(f'manager signal {signum}')
  signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
  try:
   while pending or active:
    guard()
    for k,v in list(active.items()):
     rc=v['p'].poll()
     if rc is None:continue
     v['log'].close();del active[k];r=receipt(k)
     assert r is not None,('missing receipt',k,rc)
     if jobs[k].get('stop_gate'):
      assert not r['complete'] and r['error'] is not None and int(r['steps'])==int(jobs[k].get('stop_at',60)),('stop gate',k,r)
     else:assert rc==0 and r['complete'] and not r.get('error') and r['steps']==jobs[k].get('limit',350),(k,rc,r)
    current_group=min((jobs[k]['group'] for k in pending+list(active)),default=0)
    for gpu in (0,1):
     while sum(jobs[k]['gpu']==gpu for k in active)<cfg['workers_per_gpu']:
      k=next((k for k in pending if jobs[k]['gpu']==gpu and jobs[k]['group']==current_group),None)
      if k is None:break
      assert reserved(k)<=cfg['total_physical_steps_cap' if phase=='formal' else 'engineering_steps_cap'],'dispatch would exceed interaction cap'
      pending.remove(k);log=(ROOT/'logs'/f'{k}.log').open('x')
      env={**os.environ,'E040_ROOT':str(ROOT),'HJEPA_GPU':str(gpu),'PYTHONHASHSEED':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'}
      cmd=['bash',str(W/'runtime/run.sh'),str(PYTHON),'-u',str(ROOT/'code/worker.py'),k]
      p=subprocess.Popen(cmd,env=env,cwd=W,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
      active[k]=dict(p=p,log=log,start=time.time());write(ROOT/'workers'/f'{k}.json',dict(job=k,pid=p.pid,gpu=gpu,launched=now(),start_epoch=time.time(),command=cmd))
    if time.time()-last>=30:status('running');last=time.time()
    time.sleep(3)
   if phase=='engineering':
    from validate import engineering
    engineering()
   else:
    from report import publish
    publish()
  except BaseException as exc:failure=repr(exc);traceback.print_exc()
  finally:
   for v in active.values():
    if v['p'].poll() is None:
     try:os.killpg(v['p'].pid,signal.SIGTERM)
     except ProcessLookupError:pass
   for v in active.values():
    try:v['p'].wait(timeout=20)
    except subprocess.TimeoutExpired:
     try:os.killpg(v['p'].pid,signal.SIGKILL)
     except ProcessLookupError:pass
     v['p'].wait()
    v['log'].close()
   active.clear()
   if phase=='formal' and failure:
    try:
     from report import publish
     publish()
    except BaseException as exc:write(ROOT/'REPORT_ERROR.json',dict(updated=now(),error=repr(exc)))
   status('failed' if failure else 'completed');write(ROOT/f'{phase.upper()}_EXITED.json',dict(updated=now(),failure=failure))
  if failure:raise RuntimeError(failure)
if __name__=='__main__':main()
