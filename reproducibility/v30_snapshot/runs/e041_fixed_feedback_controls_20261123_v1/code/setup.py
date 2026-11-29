from io_utils import *
OLD=W/'runs/e040_subgoal_commitment_20261122_v1'
def main():
 jobs={};eng=[];formal=[];refs={}
 for arm in ('B','FIXED','FEEDBACK'):
  for s in (42,43,44):
   for t in range(50):
    p=OLD/'done'/f'F_{arm}_s{s}_t{t}.json';r=read(p)
    assert r['complete'] and r['steps']==350 and not r['error']
    refs[f'{arm}:{s}:{t}']=dict(receipt=str(p),sha=sha(p))
 write(ROOT/'REFERENCES.json',refs)
 write(ROOT/'BANK_MANIFEST.json',{str(ROOT/'banks'/f'r42_t{t}.pt'):sha(ROOT/'banks'/f'r42_t{t}.pt') for t in range(50)})
 def add(k,s,t,a,**kw):jobs[k]=dict(seed=s,task=t,arm=a,root=42,gpu=t%2,**kw);return k
 for s in (42,43,44):
  for a in ('B','FIXED'):eng.append(add(f'E_{a}_s{s}_t0',s,0,a,phase='engineering',reference_arm=a))
  for a in ('N2','N1','O2','R1','P1'):eng.append(add(f'E_{a}_s{s}_t0',s,0,a,phase='engineering',limit=60))
 for i in (0,1):eng.append(add(f'E_REPEAT_{i}',42,1,'R1',phase='engineering',limit=60))
 for a in ('R1','P1'):
  for gate in ('hold','release'):eng.append(add(f'E_FORCE_{a}_{gate}',42,1,a,phase='engineering',limit=60,force_gate=gate))
 eng.append(add('E_STOP',42,1,'P1',phase='engineering',stop_gate=True))
 for t in range(50):
  for s in (42,43,44):
   for a in ('N2','N1','O2','R1','P1'):formal.append(add(f'F_{a}_s{s}_t{t}',s,t,a,phase='formal'))
 write(ROOT/'JOBS.json',jobs);write(ROOT/'ENGINEERING_JOBS.json',eng);write(ROOT/'FORMAL_JOBS.json',formal)
 write(ROOT/'CONFIG.json',dict(experiment='E041',created=now(),start_epoch=None,deadline_epoch=None,workers_per_gpu=8,worker_timeout_seconds=7200,first_event_seconds=900,total_physical_steps_cap=271250,engineering_steps_cap=5000,max_storage_gib=128,reserve_gib=128,automatic_retry=False,automatic_resume=False,engineering_wall_seconds=10800,total_wall_seconds=129600))
 print(dict(engineering=len(eng),formal=len(formal)))
if __name__=='__main__':main()
