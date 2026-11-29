"""Frozen task-clustered E040 reporting. No scientific result selects another job."""
from io_utils import *
import csv,math
import numpy as np
ARMS=('B','FIXED','FEEDBACK')
COMPARE=(('FEEDBACK','B'),('FEEDBACK','FIXED'),('FIXED','B'))

def interval(values,alpha=.05,bounds=(-1,1)):
 x=np.asarray(values,float);n=len(x)
 if not n:return None
 assert np.isfinite(x).all()
 rng=np.random.default_rng(20261122)
 boot=x[rng.integers(n,size=(10000,n))].mean(1)
 deg=bool(np.ptp(x)==0)
 h=(bounds[1]-bounds[0])*math.sqrt(math.log(2/alpha)/(2*n))
 return dict(mean=float(x.mean()),ci=np.quantile(boot,[alpha/2,1-alpha/2]).tolist(),clusters=n,degenerate=deg,conservative_bound_if_degenerate=[max(bounds[0],float(x.mean())-h),min(bounds[1],float(x.mean())+h)] if deg else None,bootstrap_draws=10000)

def events_for(attempt):
 cfg=read(ROOT/'CONFIG.json')
 filename=cfg.get('event_filename','COMMITMENT.pt')
 return load(Path(attempt)/filename)

def publish():
 keys=read(ROOT/'FORMAL_JOBS.json');jobs=read(ROOT/'JOBS.json');baselines=read(ROOT/'BASELINES.json');rows=[];missing=[];identities=[]
 for key in keys:
  path=ROOT/'done'/f'{key}.json'
  if not path.exists():missing.append(key);continue
  r=read(path);job=r['job'];assert job==jobs[key]
  assert r['complete'] and r['steps']==350 and not r.get('error'),key
  seed,task,arm=job['seed'],job['task'],job['arm'];assert arm in ARMS
  tr=load(Path(r['attempt'])/'trajectory.pt')
  assert len(tr['actions'])==350 and len(tr['states'])==351 and len(tr['flags'])==350
  assert int(r['success'])==int(any(flag[0] for flag in tr['flags']))
  base=read(baselines[f'{seed}:{task}']['receipt'])
  for field in ('initial_hash','bank_content_hash','world_model_sha256','normalizer_sha256','planner_seed'):
   assert r[field]==base[field],(key,field)
  if arm=='B':
   old=load(Path(base['attempt'])/'trajectory.pt')
   for field in ('states','actions','flags'):assert np.array_equal(tr[field],old[field]),('B full repeat',key,field)
   assert tr['input_hashes']==old['input_hashes'],('B input full repeat',key)
  ev=events_for(r['attempt']);assert isinstance(ev,list) and ev,('missing event chain',key)
  from validate import event_checks
  diagnostics=event_checks(ev,arm,job)
  compute=load(Path(r['attempt'])/'COMPUTE.pt')
  assert sum(c['branch']=='side' for c in compute)==2*r['side_calls']
  record_cost={}
  for branch in ('native','side'):
   branch_calls=[c for c in compute if c['branch']==branch]
   record_cost[branch+'_solver_calls']=len(branch_calls)
   record_cost[branch+'_solver_iterations']=sum(sum(c['record'].get('n_iters',[])) for c in branch_calls)
   record_cost[branch+'_solver_seconds']=sum(float(c['record'].get('wall_clock',0)) for c in branch_calls)
  numeric={k:v for k,v in r.items() if ('seconds' in k or 'calls' in k or 'iterations' in k) and isinstance(v,(int,float))}
  row=dict(key=key,seed=seed,task=task,arm=arm,success=int(r['success']),seconds=float(r['seconds']),first_success_step=next((i+1 for i,flag in enumerate(tr['flags']) if flag[0]),None),events=len(ev),holds=diagnostics['holds'],feedback_releases=diagnostics['feedback_releases'],eligible_midpoints=diagnostics['side_calls'],**record_cost,**{k:v for k,v in numeric.items() if k!='seconds'})
  rows.append(row);identities.append(dict(key=key,receipt_sha256=sha(path),attempt=r['attempt']))
 lookup={(r['seed'],r['task'],r['arm']):r for r in rows}
 # Prefix validation is independent of post-intervention success.
 for task in range(50):
  for seed in (42,43,44):
   traces=[load(Path(read(ROOT/'done'/f"{lookup[seed,task,arm]['key']}.json")['attempt'])/'trajectory.pt') for arm in ARMS if (seed,task,arm) in lookup]
   for tr in traces[1:]:
    for field in ('states','actions','flags'):
     count=11 if field=='states' else 10
     assert np.array_equal(tr[field][:count],traces[0][field][:count]),('first10 prefix',seed,task,field)
 full=[task for task in range(50) if all((seed,task,arm) in lookup for seed in (42,43,44) for arm in ARMS)]
 comparisons={}
 for a,b in COMPARE:
  vals=[np.mean([lookup[seed,task,a]['success']-lookup[seed,task,b]['success'] for seed in (42,43,44)]) for task in full]
  individual=[lookup[seed,task,a]['success']-lookup[seed,task,b]['success'] for task in full for seed in (42,43,44)]
  by_model={str(seed):interval([lookup[seed,task,a]['success']-lookup[seed,task,b]['success'] for task in full],alpha=.05/3) for seed in (42,43,44)}
  comparisons[f'{a}-{b}']=dict(task95=interval(vals),task_family98_333=interval(vals,alpha=.05/3),rescues=individual.count(1),losses=individual.count(-1),by_model_family98_333=by_model,complete_task_clusters=len(full),missing_task_clusters=50-len(full),task_effect_worst_bounds=[(sum(vals)-(50-len(full)))/50,(sum(vals)+(50-len(full)))/50])
 by={str(seed):{arm:dict(success=sum(r['success'] for r in rows if r['seed']==seed and r['arm']==arm),completed=sum(r['seed']==seed and r['arm']==arm for r in rows)) for arm in ARMS} for seed in (42,43,44)}
 costs={arm:dict(receipts=sum(r['arm']==arm for r in rows),worker_seconds=sum(r['seconds'] for r in rows if r['arm']==arm)) for arm in ARMS}
 for arm in ARMS:
  numeric_fields=set().union(*(r.keys() for r in rows if r['arm']==arm)) if any(r['arm']==arm for r in rows) else set()
  for field in numeric_fields:
   if field!='seconds' and any(tag in field for tag in ('seconds','calls','iterations')):
    costs[arm][field]=sum(float(r.get(field,0)) for r in rows if r['arm']==arm)
 def supported(label,minimum=0):
  x=comparisons[label]['task_family98_333']
  if x is None or x['degenerate'] or x['mean']<minimum or x['ci'][0]<=0:return False
  model=comparisons[label]['by_model_family98_333'];positive=sum(v is not None and v['mean']>0 for v in model.values());harmful=any(v is not None and not v['degenerate'] and v['ci'][1]<0 for v in model.values())
  return positive>=2 and not harmful
 complete=len(rows)==len(keys) and len(full)==50
 if not complete:decision='INCOMPLETE_NO_PROMOTION_NO_AUTOMATIC_RETRY'
 elif supported('FEEDBACK-B',.05) and supported('FEEDBACK-FIXED'):decision='FEEDBACK_TASK_CRITERIA_MET_COST_AND_MECHANISM_REVIEW_REQUIRED'
 elif supported('FIXED-B',.05):decision='FIXED_TASK_CRITERIA_MET_NO_ESTABLISHED_FEEDBACK_INCREMENT_COST_REVIEW_REQUIRED'
 else:decision='STOP_CURRENT_RECIPE_NO_AUTOMATIC_THRESHOLD_SEARCH_OR_EXPANSION'
 physical_steps=sum(int(r['steps'])+int(r.get('initialization_steps',5)) for path in (ROOT/'attempts').glob('*/*/result.json') for r in [read(path)])
 result=dict(updated=now(),complete=complete,completed=len(rows),planned=len(keys),missing=missing,complete_task_clusters=len(full),by_model=by,comparisons=comparisons,costs=costs,physical_steps=physical_steps,decision=decision,statistical_unit='50 official exposed tasks; three fixed checkpoints nested; frozen limited L2 screening',limitations=['not independent L3 paper confirmation','no proof premature abandonment is the dominant cause','goal identity and remaining planning horizon jointly intervene','equal solve opportunities do not mean exact equal FLOPs','small-effect power not guaranteed','no automatic further stage'])
 write(ROOT/'RESULTS.json',result);write(ROOT/'RESULT_SOURCES.json',identities)
 diagnostics={a:{field:sum(r[field] for r in rows if r['arm']==a) for field in ('events','holds','feedback_releases','eligible_midpoints')} for a in ARMS}
 cases={label:{'rescues':[dict(seed=s,task=t) for t in full for s in (42,43,44) if lookup[s,t,a]['success']>lookup[s,t,b]['success']], 'losses':[dict(seed=s,task=t) for t in full for s in (42,43,44) if lookup[s,t,a]['success']<lookup[s,t,b]['success']]} for a,b in COMPARE for label in [a+'-'+b]}
 write(ROOT/'DIAGNOSTICS.json',dict(updated=now(),by_arm=diagnostics,cases=cases,interpretation='Mechanism observations only; no unexecuted branch truth; no causal attribution from error correlation'))
 write(ROOT/'RESEARCH_DECISION.json',dict(updated=now(),decision=decision,automatic_next_stage=False,task_criteria_only=True,requires_human_scientific_cost_review=True,complete=complete))
 fields=sorted(set().union(*(r.keys() for r in rows))) if rows else ['key','seed','task','arm','success','seconds']
 with (ROOT/'RESULTS.csv').open('w') as f:
  writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
 lines=['# E040完整任务结果',f"更新{now()}；{len(rows)}/{len(keys)}回合完整，{len(full)}/50完整task块。",'', '|模型|B|FIXED|FEEDBACK|','|---|---:|---:|---:|']
 for seed in (42,43,44):lines.append('|'+str(seed)+'|'+'|'.join(f"{by[str(seed)][a]['success']}/{by[str(seed)][a]['completed']}" for a in ARMS)+'|')
 lines+=['','|比较|任务配对差|98.333%区间|救回/损害|','|---|---:|---|---:|']
 for label,c in comparisons.items():
  v=c['task_family98_333'];effect='unknown' if v is None else f"{100*v['mean']:+.2f}pp";ci='unknown' if v is None else str([round(100*z,2) for z in v['ci']])+('（退化，不作等效证据）' if v['degenerate'] else '')
  lines.append(f"|{label}|{effect}|{ci}|{c['rescues']}/{c['losses']}|")
 lines+=['',decision,'','真实部署成本与本次丢弃备用求解的对照成本须分账；未完成不计失败。无自动下一阶段。']
 (ROOT/'RESULTS.md').write_text('\n'.join(lines)+'\n');(ROOT/'RESEARCH_DECISION.md').write_text('# E040研究裁决\n\n'+decision+'\n\n'+ '\n'.join('- '+x for x in result['limitations'])+'\n')
 return result
if __name__=='__main__':publish()
