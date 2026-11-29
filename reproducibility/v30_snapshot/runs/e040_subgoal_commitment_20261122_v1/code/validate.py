"""Dynamic engineering acceptance; engineering episodes never enter scientific results."""
from io_utils import *
import math
import numpy as np

def event_checks(events,arm,job):
 assert events,'no commitment events'
 prev=-10;created={};sides=holds=releases=0
 for e in events:
  t=int(e['physical_step']);assert (t%10==0 or (t==345 and e['selected']=='native' and not e['side_computed'] and not e['eligible'])) and t>prev;prev=t
  assert e['window_start']==t-t%20 and e['deadline']==e['window_start']+20
  assert e['selected'] in ('native','hold')
  assert e['arm']==arm
  if t%20==0:
   assert not e['side_computed'] and e['selected']=='native'
   if e['reason']=='created':
    assert e['eligible'] and e['committed_goal_hash'] is not None
    created[t]=e['committed_goal_hash']
  if e['side_computed']:
   sides+=1;assert t%20==10 and e['eligible'] and e['side_restored'] is True
   assert created[e['window_start']]==e['committed_goal_hash']
   assert e['side_goal_hash']==e['committed_goal_hash']
   z0,zh,z1=e['z0'],e['zhat'],e['z1']
   err=float((z1-zh).square().mean());motion=float((zh-z0).square().mean())
   assert math.isfinite(err) and math.isfinite(motion) and err>=0 and motion>=0
   assert err==e['e'] and motion==e['m'] and bool(e['release'])==(err>motion)
   expected=arm=='FIXED' or (arm=='FEEDBACK' and not e['release'])
   if job.get('force_gate') is not None and arm=='FEEDBACK':
    assert job['phase']=='engineering';expected=job['force_gate']=='hold';assert e['forced_engineering']==job['force_gate']
   assert (e['selected']=='hold')==expected
   holds+=int(e['selected']=='hold');releases+=int(bool(e['release']))
  else:assert e['selected']=='native'
  if e['selected']=='hold':assert t%20==10 and t+10==e['deadline']
  if job.get('phase')=='formal':assert 'forced_engineering' not in e
 return dict(events=len(events),side_calls=sides,holds=holds,feedback_releases=releases)

def engineering():
 cfg=read(ROOT/'CONFIG.json');keys=read(ROOT/'ENGINEERING_JOBS.json');jobs=read(ROOT/'JOBS.json');baselines=read(ROOT/'BASELINES.json');rows={};checks=[];all_sides=0
 for key in keys:
  job=jobs[key];path=ROOT/('errors' if job.get('stop_gate') else 'done')/f'{key}.json';r=read(path);rows[key]=r
  assert r['job']==job
  if job.get('stop_gate'):assert not r['complete'] and r['steps']==41 and 'signal' in r['error']
  else:assert r['complete'] and not r.get('error') and r['steps']==job.get('limit',350)
  tr=load(Path(r['attempt'])/'trajectory.pt');events=load(Path(r['attempt'])/'COMMITMENT.pt');compute=load(Path(r['attempt'])/'COMPUTE.pt')
  assert len(tr['states'])==r['steps']+1 and len(tr['actions'])==r['steps'] and len(tr['flags'])==r['steps']
  assert len(events)==r['events_count']
  ev=event_checks(events,job['arm'],job);all_sides+=ev['side_calls'];assert ev['side_calls']==r['side_calls']
  assert sum(c['branch']=='side' for c in compute)==2*r['side_calls']
  assert all(c['level'] in (1,2) for c in compute if c['branch']=='side')
  for i,e in enumerate(events):
   if e['side_computed']:
    side=[c for c in compute if c['physical_step']==e['physical_step'] and c['branch']=='side']
    assert [c['level'] for c in side]==[2,1]
  baseline=read(baselines[f"{job['seed']}:{job['task']}"]['receipt'])
  old=load(Path(baseline['attempt'])/'trajectory.pt')
  for field in ('initial_hash','bank_content_hash','world_model_sha256','normalizer_sha256','planner_seed'):assert r[field]==baseline[field],(key,field)
  for field in ('states','actions','flags'):
   n=11 if field=='states' else 10
   assert np.array_equal(tr[field][:n],old[field][:n]),('first10 native prefix',key,field)
  assert tr['input_hashes'][:11]==old['input_hashes'][:11]
  if job['arm']=='B':
   assert r['baseline_exact'] is True and r['steps']==350
   for field in ('states','actions','flags'):assert np.array_equal(tr[field],old[field]),('B full exact',key,field)
   assert tr['input_hashes']==old['input_hashes'],('B full input exact',key)
  checks.append(dict(key=key,complete=r['complete'],steps=r['steps'],native_first10_exact=True,event_chain=ev,side_state_restored=True))
 assert all_sides>0,'no actual side branch covered'
 for seed in (42,43,44):
  first=[]
  for arm in ('B','FIXED','FEEDBACK'):
   tr=load(Path(rows[f'E_{arm}_s{seed}_t0']['attempt'])/'trajectory.pt');first.append(tr)
  for tr in first[1:]:
   for field in ('states','actions','flags'):assert np.array_equal(tr[field][:11 if field=='states' else 10],first[0][field][:11 if field=='states' else 10])
 a,b=[load(Path(rows[f'E_REPEAT_FIXED_{i}']['attempt'])/'trajectory.pt') for i in (0,1)]
 for field in ('states','actions','flags','input_hashes','solve_hashes','witness_hashes'):
  assert digest(a[field])==digest(b[field]),('same GPU repeated trajectory',field)
 for forced in ('hold','release'):
  r=rows[f'E_FORCE_{forced}'];ev=load(Path(r['attempt'])/'COMMITMENT.pt');eligible=[e for e in ev if e['side_computed']]
  assert eligible,('forced branch missing',forced)
  assert all(e['selected']==('hold' if forced=='hold' else 'native') for e in eligible)
 # Estimate before dispatch from full-load engineering. Deliberately conservative;
 # neither GPU-hours nor a scientific speed claim.
 done=[r for r in rows.values() if r['complete']]
 def full_worker_seconds(r):
  key=next(k for k,v in rows.items() if v is r);meta=read(ROOT/'workers'/f'{key}.json')
  from datetime import datetime
  return max(float(r['seconds']),datetime.fromisoformat(r['updated']).timestamp()-float(meta.get('start_epoch',datetime.fromisoformat(meta['launched']).timestamp())))
 max_seconds_per_step=max(full_worker_seconds(r)/r['steps'] for r in done)
 estimated_formal_wall_seconds=1.5*450*350*max_seconds_per_step/(2*cfg['workers_per_gpu'])
 seconds_remaining=cfg['deadline_epoch']-time.time()
 assert estimated_formal_wall_seconds<seconds_remaining,('cost gate cannot fit fixed wall budget',estimated_formal_wall_seconds,seconds_remaining)
 def bytes_in(folder):return sum(p.stat().st_size for p in Path(folder).rglob('*') if p.is_file() and not p.is_symlink())
 max_bytes_per_step=max(bytes_in(r['attempt'])/r['steps'] for r in done)
 estimated_total_storage_bytes=storage()+1.5*450*350*max_bytes_per_step
 assert estimated_total_storage_bytes<cfg['max_storage_gib']*2**30,('storage projection too large',estimated_total_storage_bytes)
 total=sum(int(r['steps'])+int(r.get('initialization_steps',5)) for p in (ROOT/'attempts').glob('*/*/result.json') for r in [read(p)])
 assert total<=cfg['engineering_steps_cap']
 result=dict(passed=True,updated=now(),checks=checks,physical_steps=total,side_calls=all_sides,all_three_full_B_exact=True,first10_all_arm_prefix_exact=True,same_gpu_repeat_exact=True,forced_hold_release_covered=True,signal_partial_saved=True,cost_gate=dict(estimated_formal_wall_seconds=estimated_formal_wall_seconds,remaining_wall_seconds=seconds_remaining,safety_multiplier=1.5,maximum_engineering_seconds_per_step=max_seconds_per_step,estimated_total_storage_gib=estimated_total_storage_bytes/2**30,not_gpu_hours=True),limitations=['same solve opportunities, not exact equal FLOPs','goal identity and remaining horizon jointly intervene'])
 write(ROOT/'ENGINEERING_VALIDATION.json',result)
 (ROOT/'ENGINEERING_VALIDATION.md').write_text('# E040工程验收\n\n'+json.dumps(clean(result),ensure_ascii=False,indent=2)+'\n\n工程回合不进入科学效果表。\n')
 return result
