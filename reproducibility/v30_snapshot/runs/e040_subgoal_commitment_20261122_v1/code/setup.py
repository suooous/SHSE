from io_utils import *
import shutil

def main():
 old=W/'runs/e037_graph_execution_20261121_v1'
 baselines={};assets={};jobs={};eng=[];formal=[]
 for seed in (42,43,44):
  for name in ('ant_hjepa_l3_object.ckpt','normalizer.pt'):
   p=ROOT/'assets'/f'seed{seed}'/name;assets[str(p)]=sha(p)
  for task in range(50):
   p=old/'done'/f'F_B_s{seed}_t{task}.json';row=read(p)
   assert row['complete'] and row['steps']==350 and row['error'] is None
   wit=Path(row['attempt'])/'witnesses/0040.pt'
   assert row['world_model_sha256']==assets[str(ROOT/'assets'/f'seed{seed}'/'ant_hjepa_l3_object.ckpt')]
   assert row['bank_content_hash']==load(ROOT/'banks'/f'r42_t{task}.pt')['content_hash']
   baselines[f'{seed}:{task}']=dict(receipt=str(p),receipt_sha=sha(p),attempt=row['attempt'],witness_sha=sha(wit),initial_hash=row['initial_hash'])
 assets[str(ROOT/'assets/tasks.pt')]=sha(ROOT/'assets/tasks.pt')
 write(ROOT/'ASSET_MANIFEST.json',assets);write(ROOT/'BASELINES.json',baselines)
 write(ROOT/'BANK_MANIFEST.json',{str(p):sha(p) for p in (ROOT/'banks').glob('r42_t*.pt')})
 def add(k,s,t,a,gpu,**kw):jobs[k]=dict(seed=s,task=t,arm=a,root=42,gpu=gpu,**kw);return k
 for s in (42,43,44):
  eng.append(add(f'E_B_s{s}_t0',s,0,'B',0,phase='engineering'))
  for a in ('FIXED','FEEDBACK'):eng.append(add(f'E_{a}_s{s}_t0',s,0,a,0,limit=60,phase='engineering'))
 for i in (0,1):eng.append(add(f'E_REPEAT_FIXED_{i}',42,1,'FIXED',1,limit=60,phase='engineering'))
 eng.append(add('E_STOP',42,1,'FIXED',1,stop_gate=True,phase='engineering'))
 for gate in ('hold','release'):eng.append(add(f'E_FORCE_{gate}',42,1,'FEEDBACK',1,force_gate=gate,limit=40,phase='engineering'))
 for t in range(50):
  for s in (42,43,44):
   for a in ('B','FIXED','FEEDBACK'):formal.append(add(f'F_{a}_s{s}_t{t}',s,t,a,t%2,phase='formal'))
 write(ROOT/'JOBS.json',jobs);write(ROOT/'ENGINEERING_JOBS.json',eng);write(ROOT/'FORMAL_JOBS.json',formal)
 write(ROOT/'CONFIG.json',dict(experiment='E040',created=now(),start_epoch=None,deadline_epoch=None,workers_per_gpu=8,worker_timeout_seconds=7200,first_event_seconds=900,total_physical_steps_cap=162250,engineering_steps_cap=2500,max_storage_gib=128,reserve_gib=64,automatic_retry=False,automatic_resume=False,engineering_wall_seconds=7200,total_wall_seconds=86400))
 print('prepared',len(eng),len(formal),len(baselines))
if __name__=='__main__':main()
