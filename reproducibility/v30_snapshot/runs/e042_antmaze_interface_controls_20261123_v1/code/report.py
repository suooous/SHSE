from io_utils import *
import csv,math,numpy as np
ARMS=('B','FIXED','N1','A1','A2')
def interval(x,alpha=.0125):
    x=np.asarray(x,float);n=len(x)
    if not n:return None
    rng=np.random.default_rng(20261123);boot=x[rng.integers(n,size=(10000,n))].mean(1);mean=float(x.mean());half=math.sqrt(2*math.log(2/alpha)/n)
    return dict(mean=mean,ci=np.quantile(boot,[alpha/2,1-alpha/2]).tolist(),clusters=n,degenerate=bool(np.ptp(x)==0),conservative_bounded_ci=[max(-1,mean-half),min(1,mean+half)])
def publish():
    refs=read(ROOT/'REFERENCES.json');jobs=read(ROOT/'JOBS.json');rows=[];lookup={};missing=[];sources=[]
    for arm in ARMS:
        for s in (42,43,44):
            for t in range(50):
                path=ROOT/'done'/f'F_{arm}_s{s}_t{t}.json' if arm in ('A1','A2') else Path(refs[f'{arm}:{s}:{t}']['receipt'])
                if not path.exists():missing.append(dict(arm=arm,seed=s,task=t));continue
                if arm not in ('A1','A2'):assert sha(path)==refs[f'{arm}:{s}:{t}']['sha']
                r=read(path);assert r['complete'] and r['steps']==350 and not r['error']
                trace=load(Path(r['attempt'])/'trajectory.pt')
                assert len(trace['states'])==351 and len(trace['actions'])==350 and len(trace['flags'])==350 and len(trace['input_hashes'])==350
                assert int(any(bool(z[0]) for z in trace['flags']))==r['success']
                if arm in ('A1','A2'):
                    assert r['job']==jobs[f'F_{arm}_s{s}_t{t}']
                    from validate import event_checks
                    event_checks(load(Path(r['attempt'])/'COMMITMENT.pt'),arm,r['job'])
                base=read(refs[f'B:{s}:{t}']['receipt'])
                for k in ('initial_hash','bank_content_hash','world_model_sha256','normalizer_sha256','planner_seed'):assert r[k]==base[k],(arm,s,t,k)
                row=dict(arm=arm,seed=s,task=t,success=r['success'],seconds=r['seconds'],side_calls=r['side_calls'],native_seconds=r['native_seconds'],side_seconds=r['side_seconds'],reused=arm not in ('A1','A2'))
                rows.append(row);lookup[s,t,arm]=r;sources.append(dict(arm=arm,seed=s,task=t,path=str(path),sha256=sha(path)))
    full=[t for t in range(50) if all((s,t,a) in lookup for s in (42,43,44) for a in ('N1','A1','A2'))]
    comparisons={}
    for arm in ('A1','A2'):
        vals=[np.mean([lookup[s,t,'N1']['success']-lookup[s,t,arm]['success'] for s in (42,43,44)]) for t in full]
        diff=[lookup[s,t,'N1']['success']-lookup[s,t,arm]['success'] for t in full for s in (42,43,44)]
        comparisons['N1-'+arm]=dict(task98_75=interval(vals),task95=interval(vals,.05),by_model={str(s):dict(task98_75=interval([lookup[s,t,'N1']['success']-lookup[s,t,arm]['success'] for t in full]),task95=interval([lookup[s,t,'N1']['success']-lookup[s,t,arm]['success'] for t in full],.05)) for s in (42,43,44)},rescues=diff.count(1),losses=diff.count(-1),missing_worst_bounds=[(sum(vals)-(50-len(full)))/50,(sum(vals)+(50-len(full)))/50])
    by={str(s):{a:dict(success=sum(x['success'] for x in rows if x['seed']==s and x['arm']==a),completed=sum(x['seed']==s and x['arm']==a for x in rows)) for a in ARMS} for s in (42,43,44)}
    totals={a:dict(success=sum(x['success'] for x in rows if x['arm']==a),completed=sum(x['arm']==a for x in rows)) for a in ARMS}
    costs={a:{k:sum(x[k] for x in rows if x['arm']==a) for k in ('seconds','side_calls','native_seconds','side_seconds')} for a in ARMS}
    complete=len(full)==50 and not missing
    result=dict(updated=now(),complete=complete,new_completed=sum(not x['reused'] for x in rows),new_planned=300,full_task_clusters=len(full),by_model=by,overall=totals,recorded_cost_totals=costs,comparisons=comparisons,missing=missing,physical_steps=sum(read(p)['steps']+5 for p in (ROOT/'attempts').glob('*/*/result.json')),decision='COMPLETE_REQUIRES_SCIENTIFIC_REVIEW_NO_AUTOMATIC_NEXT_STAGE' if complete else 'INCOMPLETE_NO_PROMOTION_NO_AUTOMATIC_RETRY',limitations=['same historically exposed official50; not independent-task confirmation','task is cluster; checkpoints fixed','route and target-space replacements are composite','historical timing is not deployment speedup evidence'])
    write(ROOT/'RESULTS.json',result);write(ROOT/'RESULT_SOURCES.json',sources);write(ROOT/'RESEARCH_DECISION.json',dict(updated=now(),decision=result['decision'],automatic_next_stage=False))
    with (ROOT/'RESULTS.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=['arm','seed','task','success','seconds','side_calls','native_seconds','side_seconds','reused']);writer.writeheader();writer.writerows(rows)
    lines=['# E042 AntMaze两项接口对照',f"新增{result['new_completed']}/300；完整task块{len(full)}/50；历史B/F/N1复用。",'','|模型|'+'|'.join(ARMS)+'|','|---|'+'---:|'*len(ARMS)]
    for s in (42,43,44):lines.append('|'+str(s)+'|'+'|'.join(f"{by[str(s)][a]['success']}/{by[str(s)][a]['completed']}" for a in ARMS)+'|')
    lines.append('|总体|'+'|'.join(f"{totals[a]['success']}/{totals[a]['completed']}" for a in ARMS)+'|')
    lines+=['','|比较|差值pp|98.75%任务区间pp|','|---|---:|---|']
    for name,x in comparisons.items():
        v=x['task98_75'];lines.append(f"|{name}|"+('unknown|unknown|' if v is None else f"{v['mean']*100:+.2f}|{[round(z*100,2) for z in v['ci']]}|"))
    lines+=['',result['decision'],'未完成不是任务失败；不自动扩样、重试、启动其他环境或下一阶段。']
    (ROOT/'RESULTS.md').write_text('\n'.join(lines)+'\n');(ROOT/'RESEARCH_DECISION.md').write_text(result['decision']+'\n')
    return result
if __name__=='__main__':publish()
