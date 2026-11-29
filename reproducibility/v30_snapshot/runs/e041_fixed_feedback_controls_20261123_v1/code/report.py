from io_utils import *
import csv,math
import numpy as np
ARMS=('B','FIXED','FEEDBACK','N2','N1','O2','R1','P1')
NEW=('N2','N1','O2','R1','P1')
COEFFS={'N2-B':{'N2':1,'B':-1},'target_effect':{'FIXED':.5,'N1':-.5,'O2':.5,'N2':-.5},'short_horizon_effect':{'FIXED':.5,'O2':-.5,'N1':.5,'N2':-.5},'interaction':{'FIXED':1,'N1':-1,'O2':-1,'N2':1},'R1-FIXED':{'R1':1,'FIXED':-1},'R1-FEEDBACK':{'R1':1,'FEEDBACK':-1},'P1-FIXED':{'P1':1,'FIXED':-1},'P1-R1':{'P1':1,'R1':-1},'N1-B':{'N1':1,'B':-1},'O2-B':{'O2':1,'B':-1}}
def interval(x,alpha=.005,bound=1):
 x=np.asarray(x,float);n=len(x)
 if not n:return None
 rng=np.random.default_rng(20261123);boot=x[rng.integers(n,size=(10000,n))].mean(1);mean=float(x.mean());deg=np.ptp(x)==0;h=2*bound*math.sqrt(math.log(2/alpha)/(2*n))
 return dict(mean=mean,ci=np.quantile(boot,[alpha/2,1-alpha/2]).tolist(),clusters=n,degenerate=bool(deg),conservative_if_degenerate=[max(-bound,mean-h),min(bound,mean+h)] if deg else None)
def publish():
 refs=read(ROOT/'REFERENCES.json');jobs=read(ROOT/'JOBS.json');rows=[];missing=[];lookup={};sources=[]
 for arm in ARMS:
  for s in (42,43,44):
   for t in range(50):
    path=Path(refs[f'{arm}:{s}:{t}']['receipt']) if arm not in NEW else ROOT/'done'/f'F_{arm}_s{s}_t{t}.json'
    if not path.exists():missing.append(dict(arm=arm,seed=s,task=t));continue
    if arm not in NEW:assert sha(path)==refs[f'{arm}:{s}:{t}']['sha']
    r=read(path);assert r['complete'] and not r.get('error') and r['steps']==350
    if arm in NEW:assert r['job']==jobs[f'F_{arm}_s{s}_t{t}']
    tr=load(Path(r['attempt'])/'trajectory.pt');assert len(tr['actions'])==350 and len(tr['states'])==351
    assert int(any(f[0] for f in tr['flags']))==r['success']
    base=read(refs[f'B:{s}:{t}']['receipt'])
    for field in ('initial_hash','bank_content_hash','world_model_sha256','normalizer_sha256','planner_seed'):assert r[field]==base[field],(arm,s,t,field)
    diag=None
    if arm in NEW:
     from validate import event_checks
     ev=load(Path(r['attempt'])/'COMMITMENT.pt');diag=event_checks(ev,arm,r['job'])
    row=dict(arm=arm,seed=s,task=t,success=r['success'],seconds=r['seconds'],side_calls=r['side_calls'],native_seconds=r['native_seconds'],side_seconds=r['side_seconds'],reused=arm not in NEW)
    rows.append(row);lookup[s,t,arm]=r;sources.append(dict(arm=arm,seed=s,task=t,receipt=str(path),sha256=sha(path)))
 # Exact one-decision policy check against genuinely executed complete F/R1 branches.
 p1_checks=0
 for s in (42,43,44):
  for t in range(50):
   if not all((s,t,a) in lookup for a in ('P1','R1','FIXED')):continue
   p=lookup[s,t,'P1'];ev=load(Path(p['attempt'])/'COMMITMENT.pt');chosen=any(e.get('chosen_release') for e in ev)
   target=lookup[s,t,'R1' if chosen else 'FIXED'];a=load(Path(p['attempt'])/'trajectory.pt');b=load(Path(target['attempt'])/'trajectory.pt')
   for k in ('states','actions','flags','input_hashes'):assert digest(a[k])==digest(b[k]),('P1 exact branch selection',s,t,k)
   p1_checks+=1
 full=[t for t in range(50) if all((s,t,a) in lookup for s in (42,43,44) for a in ARMS)]
 comparisons={}
 for label,c in COEFFS.items():
  bound=sum(v for v in c.values() if v>0)
  vals=[np.mean([sum(v*lookup[s,t,a]['success'] for a,v in c.items()) for s in (42,43,44)]) for t in full]
  comparisons[label]=dict(task99_5=interval(vals,bound=bound),task95=interval(vals,.05,bound),by_model={str(s):interval([sum(v*lookup[s,t,a]['success'] for a,v in c.items()) for t in full],bound=bound) for s in (42,43,44)},missing_worst_bounds=[(sum(vals)-bound*(50-len(full)))/50,(sum(vals)+bound*(50-len(full)))/50])
 for arm in NEW:
  comparisons[arm+'-FIXED_descriptive']=dict(task95=interval([np.mean([lookup[s,t,arm]['success']-lookup[s,t,'FIXED']['success'] for s in (42,43,44)]) for t in full],.05))
 by={str(s):{a:dict(success=sum(r['success'] for r in rows if r['seed']==s and r['arm']==a),completed=sum(r['seed']==s and r['arm']==a for r in rows)) for a in ARMS} for s in (42,43,44)}
 rescues={}
 for a in NEW:
  for b in ('B','FIXED','FEEDBACK'):
   diff=[lookup[s,t,a]['success']-lookup[s,t,b]['success'] for t in full for s in (42,43,44)]
   rescues[a+'-'+b]=dict(rescues=diff.count(1),losses=diff.count(-1))
 complete=len(full)==50 and not missing;cost={a:{k:sum(r[k] for r in rows if r['arm']==a) for k in ('seconds','side_calls','native_seconds','side_seconds')} for a in ARMS}
 result=dict(updated=now(),complete=complete,new_completed=sum(not r['reused'] for r in rows),new_planned=750,all_rows=len(rows),full_task_clusters=len(full),missing=missing,by_model=by,comparisons=comparisons,rescues=rescues,costs=cost,p1_exact_complete_branch_checks=p1_checks,physical_steps=sum(int(read(p)['steps'])+5 for p in (ROOT/'attempts').glob('*/*/result.json')),decision='COMPLETE_FROZEN_COMPARISON_REQUIRES_SCIENTIFIC_REVIEW_NO_AUTOMATIC_NEXT_STAGE' if complete else 'INCOMPLETE_NO_PROMOTION_NO_AUTOMATIC_RETRY',limitations=['official50 historically exposed benchmark; not independent confirmation','fixed checkpoints nested in tasks','horizon includes dense projection and optimization dimensions','equal solve opportunities not equal FLOPs','historical timing is not a concurrent cost control','P1 information contribution confounded by release frequency'])
 write(ROOT/'RESULTS.json',result);write(ROOT/'RESULT_SOURCES.json',sources);write(ROOT/'DIAGNOSTICS.json',dict(p1_exact_checks=p1_checks,rescues=rescues));write(ROOT/'RESEARCH_DECISION.json',dict(updated=now(),decision=result['decision'],automatic_next_stage=False))
 with (ROOT/'RESULTS.csv').open('w') as f:
  z=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ['arm']);z.writeheader();z.writerows(rows)
 lines=['# E041完整方法比较',f"{now()}；新增{result['new_completed']}/750，完整task块{len(full)}/50。",'', '|模型|'+'|'.join(ARMS)+'|','|---|'+'---:|'*len(ARMS)]
 for s in (42,43,44):lines.append('|'+str(s)+'|'+'|'.join(f"{by[str(s)][a]['success']}/{by[str(s)][a]['completed']}" for a in ARMS)+'|')
 lines+=['','|预定比较|差值pp|99.5%任务区间pp|','|---|---:|---|']
 for label in COEFFS:
  v=comparisons[label]['task99_5'];lines.append('|'+label+'|'+('unknown|unknown|' if v is None else f"{v['mean']*100:+.2f}|{[round(x*100,2) for x in v['ci']]}|"))
 lines+=['',result['decision'],'','未完成不是方法失败。旧三臂复用，计时不作同批等成本证明。无自动下一阶段。']
 (ROOT/'RESULTS.md').write_text('\n'.join(lines)+'\n');(ROOT/'RESEARCH_DECISION.md').write_text(result['decision']+'\n')
 return result
if __name__=='__main__':publish()
