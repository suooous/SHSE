from io_utils import *
import numpy as np,math

def event_checks(events,arm,job):
 assert events
 used=False;first=None;side=release_count=0
 for e in events:
  t=e['physical_step'];assert t%10==0 or t==345
  assert e['arm']==arm and e['window_start']==t-t%20
  if not e['side_computed']:continue
  side+=1;assert t%20==10 and e['side_restored']
  err=float((e['z1']-e['zhat']).square().mean());motion=float((e['zhat']-e['z0']).square().mean())
  assert err==e['e'] and motion==e['m'] and e['release']==(err>motion)
  expected_h=2 if arm in ('N2','O2') else 1
  assert e['side_horizon']==expected_h
  assert e['side_target']==('new' if arm in ('N2','N1') else 'old')
  assert e['side_goal_hash']==e['native_goal_hash' if arm in ('N2','N1') else 'committed_goal_hash']
  assert math.isfinite(e['old_goal_distance_start']) and math.isfinite(e['old_goal_distance_now'])
  assert float((e['old_goal_z_start']-e['committed_goal']).square().mean())==e['old_goal_distance_start']
  assert float((e['old_goal_z_now']-e['committed_goal']).square().mean())==e['old_goal_distance_now']
  assert e['no_progress']==(e['old_goal_distance_now']>=e['old_goal_distance_start'])
  opp=bool(e['release'] and not used)
  if e.get('forced_opportunity'):assert job['phase']=='engineering';opp=not used
  if opp:used=True;first=t
  assert e['opportunity']==opp and e['first_opportunity']==first and e['decision_used_after']==used
  if arm in ('N2','N1','O2','FIXED'):assert e['selected']=='hold'
  elif arm=='B':assert e['selected']=='native'
  elif arm=='FEEDBACK':assert (e['selected']=='native')==e['release']
  else:
   chosen=opp and (arm=='R1' or e['no_progress'])
   if job.get('force_gate'):chosen=opp and job['force_gate']=='release'
   assert e['chosen_release']==chosen and (e['selected']=='native')==chosen
   release_count+=int(chosen)
  if job['phase']=='formal':assert not e.get('forced_opportunity') and not job.get('force_gate')
 assert release_count<=1
 return dict(side_calls=side,chosen_releases=release_count,first_opportunity=first)

def engineering():
 cfg=read(ROOT/'CONFIG.json');rows={};checks=[]
 for k in read(ROOT/'ENGINEERING_JOBS.json'):
  j=read(ROOT/'JOBS.json')[k];r=read(ROOT/('errors' if j.get('stop_gate') else 'done')/f'{k}.json');rows[k]=r
  assert r['job']==j
  if j.get('stop_gate'):assert not r['complete'] and r['steps']==41 and 'signal' in r['error']
  else:assert r['complete'] and r['error'] is None and r['steps']==j.get('limit',350)
  tr=load(Path(r['attempt'])/'trajectory.pt');ev=load(Path(r['attempt'])/'COMMITMENT.pt')
  assert len(tr['states'])==r['steps']+1 and len(tr['actions'])==r['steps']
  c=event_checks(ev,j['arm'],j);assert c['side_calls']==r['side_calls']
  if j.get('reference_arm'):assert r['reference_exact'] is True
  checks.append(dict(key=k,**c))
 for gate in ('hold','release'):
  for arm in ('R1','P1'):
   r=rows[f'E_FORCE_{arm}_{gate}'];ev=load(Path(r['attempt'])/'COMMITMENT.pt')
   assert any(e.get('opportunity') for e in ev)
   assert sum(bool(e.get('chosen_release')) for e in ev)==int(gate=='release')
 a,b=[load(Path(rows[f'E_REPEAT_{i}']['attempt'])/'trajectory.pt') for i in (0,1)]
 for f in ('states','actions','flags','input_hashes','solve_hashes','witness_hashes'):assert digest(a[f])==digest(b[f]),f
 used=sum(int(read(p)['steps'])+5 for p in (ROOT/'attempts').glob('*/*/result.json'));assert used<=cfg['engineering_steps_cap']
 complete=[r for r in rows.values() if r['complete']]
 def elapsed(r):
  k=next(k for k,x in rows.items() if x is r);meta=read(ROOT/'workers'/f'{k}.json')
  from datetime import datetime
  return datetime.fromisoformat(r['updated']).timestamp()-meta['start_epoch']
 rate=max(elapsed(r)/r['steps'] for r in complete)
 projection=1.5*750*350*rate/16
 assert projection<cfg['deadline_epoch']-time.time(),('wall projection',projection)
 def size(r):return sum(p.stat().st_size for p in Path(r['attempt']).rglob('*') if p.is_file())
 store=storage()+1.5*750*350*max(size(r)/r['steps'] for r in complete)
 assert store<cfg['max_storage_gib']*2**30,('storage projection',store/2**30)
 result=dict(passed=True,updated=now(),checks=checks,physical_steps=used,all_three_B_FIXED_full_exact=True,repeat_exact=True,forced_single_hold_release=True,signal_partial_saved=True,projected_formal_hours=projection/3600,projected_storage_gib=store/2**30)
 write(ROOT/'ENGINEERING_VALIDATION.json',result);(ROOT/'ENGINEERING_VALIDATION.md').write_text('# E041工程验收\n\n'+json.dumps(result,ensure_ascii=False,indent=2)+'\n')
 return result
