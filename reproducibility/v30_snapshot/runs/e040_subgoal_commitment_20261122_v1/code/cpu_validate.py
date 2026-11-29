from io_utils import *
import numpy as np
from commitment import decision

def main():
 checks=[]
 for e,m,expected in [(0.,0.,False),(1.,0.,True),(0.,1.,False),(1.,1.,False),(2.,1.,True)]:
  assert decision(e,m)==expected
 checks.append('finite zero tie and both sides of e>m')
 for e,m in [(float('nan'),1),(float('inf'),1),(-1,1),(1,-1)]:
  try:decision(e,m)
  except AssertionError:continue
  raise AssertionError('nonfinite/negative accepted')
 checks.append('invalid feedback fails')
 jobs=read(ROOT/'JOBS.json');eng=read(ROOT/'ENGINEERING_JOBS.json');formal=read(ROOT/'FORMAL_JOBS.json')
 assert len(formal)==450 and len(set(formal))==450
 assert {(jobs[k]['seed'],jobs[k]['task'],jobs[k]['arm']) for k in formal}=={(s,t,a) for s in (42,43,44) for t in range(50) for a in ('B','FIXED','FEEDBACK')}
 assert all(jobs[k]['gpu']==jobs[k]['task']%2 and jobs[k]['root']==42 for k in formal)
 eng_cost=sum(jobs[k].get('limit',41 if jobs[k].get('stop_gate') else 350)+5 for k in eng)
 assert eng_cost<=2500 and eng_cost+450*355<=162250
 checks.append('A1 complete paired schedule and fixed caps')
 from validate import event_checks
 import torch
 ev0=dict(physical_step=0,window_start=0,deadline=20,arm='FEEDBACK',selected='native',side_computed=False,eligible=True,reason='created',committed_goal_hash='g')
 ev1=dict(physical_step=10,window_start=0,deadline=20,arm='FEEDBACK',selected='hold',side_computed=True,eligible=True,reason='feedback_keep',side_restored=True,committed_goal_hash='g',side_goal_hash='g',z0=torch.tensor([0.]),zhat=torch.tensor([1.]),z1=torch.tensor([1.]),e=0.,m=1.,release=False)
 ev2=dict(physical_step=20,window_start=20,deadline=40,arm='FEEDBACK',selected='native',side_computed=False,eligible=True,reason='created',committed_goal_hash='g2')
 assert event_checks([ev0,ev1,ev2],'FEEDBACK',dict(phase='formal'))['holds']==1
 checks.append('event identity original deadline and feedback held branch')
 bad=dict(ev1,deadline=30)
 try:event_checks([ev0,bad],'FEEDBACK',dict(phase='formal'))
 except AssertionError:pass
 else:raise AssertionError('renewed deadline accepted')
 checks.append('renewed deadline is rejected')
 from report import interval
 assert interval([0,0,0],alpha=.05/3)['degenerate']
 assert interval([1,-1,0],alpha=.05/3)['clusters']==3
 checks.append('task interval degenerate caveat')
 for name in ('ASSET_MANIFEST.json','BANK_MANIFEST.json'):
  for p,h in read(ROOT/name).items():assert sha(p)==h
 checks.append('model normalizer task banks hashes')
 write(ROOT/'CPU_VALIDATION.json',dict(passed=True,updated=now(),checks=checks,engineering_steps_planned=eng_cost,formal_episodes=450,unit='50 tasks, three fixed model checkpoints nested',gpu_forward=False,environment_steps=0))
 print('CPU checks passed',eng_cost)
if __name__=='__main__':main()
