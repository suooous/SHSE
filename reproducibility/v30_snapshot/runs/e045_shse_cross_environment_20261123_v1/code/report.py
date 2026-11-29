from io_utils import *
import csv,math

def main():
    import numpy as np
    parent=W/'runs/e043_fourroom_pusht_baselines_20261123_v1';base_rows=list(csv.DictReader((parent/'RESULTS.csv').open()));provenance=read(ROOT/'TASK_PROVENANCE.json');rows=[]
    for p in sorted((ROOT/'receipts').glob('F_*.json')):
        r=read(p);j=r['job']
        if not r['complete']:continue
        rows.append(dict(group=j['group'],arm=j['arm'],seed=j['seed'],task=j['task'],source_episode=provenance[j['env']]['source_episode_ids'][j['task']],success=int(r['success']),steps=r['steps'],side_calls=r['side_calls'],native_seconds=r['native_seconds'],side_seconds=r['side_seconds'],elapsed=r['elapsed'],receipt_sha=sha(p),trace_sha=r['trace_sha']))
    with (ROOT/'RESULTS.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['group','arm','seed','task','source_episode','success','steps','side_calls','native_seconds','side_seconds','elapsed','receipt_sha','trace_sha']);w.writeheader();w.writerows(rows)
    baseline={(x['group'],int(x['checkpoint_seed']),int(x['task'])):int(x['success']) for x in base_rows}
    rng=np.random.default_rng(20261123);results={}
    lines=['# E045 SHSE跨环境结果','',f'{now()}；新增完整{len(rows)}/600。B历史复用不计新增；没有新训练。','','|环境配置|方法|42|43|44|总体|成功率|相对同条件B|','|---|---|---|---|---|---|---|---|']
    bsummary=read(parent/'RESULTS.json')['groups']
    for group in ('fourroom_l3','pusht_l3'):
        results[group]=dict(B=bsummary[group])
        b=bsummary[group];lines.append(f"|{group}|原生B（复用）|{b['per_seed']['42']['success']}/50|{b['per_seed']['43']['success']}/50|{b['per_seed']['44']['success']}/50|{b['success']}/150|{b['rate']:.2f}%|—|")
        for arm in ('FIXED','N1'):
            a=[x for x in rows if x['group']==group and x['arm']==arm];n=len(a);k=sum(x['success'] for x in a);per={s:dict(success=sum(x['success'] for x in a if x['seed']==s),completed=sum(x['seed']==s for x in a)) for s in (42,43,44)}
            v=dict(success=k,completed=n,planned=150,rate=100*k/n if n else None,per_seed=per,delta_pp=None,ci9875=None)
            if n==150:
                dif=[x['success']-baseline[(group,x['seed'],x['task'])] for x in a];ids=sorted({x['source_episode'] for x in a});delta=np.array([sum(d for x,d in zip(a,dif) if x['source_episode']==c) for c in ids]);den=np.array([sum(x['source_episode']==c for x in a) for c in ids]);pick=rng.integers(len(ids),size=(10000,len(ids)));boot=100*delta[pick].sum(1)/den[pick].sum(1)
                v.update(delta_pp=100*sum(dif)/150,ci9875=np.percentile(boot,[.625,99.375]).tolist(),gains=sum(d==1 for d in dif),losses=sum(d==-1 for d in dif),per_seed_net={s:sum(d for x,d in zip(a,dif) if x['seed']==s) for s in (42,43,44)},side_calls=sum(x['side_calls'] for x in a))
            results[group][arm]=v;cells=[f"{per[s]['success']}/{per[s]['completed']}" for s in (42,43,44)];rate=f'{100*k/n:.2f}%' if n else '—';delta=f"{v['delta_pp']:+.2f}pp" if v['delta_pp'] is not None else '未齐'
            lines.append('|'+ '|'.join([group,arm,*cells,f'{k}/{n}',rate,delta])+'|')
    write(ROOT/'RESULTS.json',dict(updated=now(),complete=len(rows)==600,completed=len(rows),planned=600,groups=results,pusht_l2_strong_reference=bsummary['pusht_l2'],statistics='4 primary comparisons Bonferroni98.75%;10000 source-cluster ratio bootstrap seed20261123',new_training=0,automatic_next_stage=False))
    lines+=['','FIXED为保持主实例，N1为刷新简化对照，不按环境择优。Push-T L2原生强参考61/150=40.67%，当前SHSE依赖L3链，未改造L2。所有增益只相对E043同条件B，论文/E044是外部或不同协议参考；原生+side实际计算额外，worker时间不等于部署加速。','', '最终科学解释待复核；不自动扩样/训练。']
    (ROOT/'RESULTS.md').write_text('\n'.join(lines)+'\n');(ROOT/'RESEARCH_DECISION.md').write_text('# E045研究复核状态\n\n'+('600新增完整，等待科学复核，不自动下一阶段。' if len(rows)==600 else '正式未齐，保留所有完整/异常，不作晋升。')+'\n')
    print('result rows',len(rows))
if __name__=='__main__':main()
