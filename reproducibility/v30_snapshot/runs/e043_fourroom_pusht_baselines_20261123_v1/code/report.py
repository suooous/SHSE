"""Read frozen receipts; no model forward or new environment interaction."""
import csv,math
from io_utils import *
def main():
    import numpy as np
    jobs=read(ROOT/'JOBS.json');rows=[];groups={};provenance=read(ROOT/'TASK_PROVENANCE.json');rng=np.random.default_rng(20261123)
    for k,j in jobs.items():
        if j['phase']!='formal':continue
        p=ROOT/'receipts'/f'{k}.json'
        if not p.exists():continue
        r=read(p)
        if not r['complete']:continue
        assert r['steps']==(210 if j['env']=='fourroom' else 90)
        rows.append(dict(group=j['group'],checkpoint_seed=j['seed'],task=j['task'],source_episode=provenance[j['env']]['source_episode_ids'][j['task']],success=int(r['success']),steps=r['steps'],seconds=r['elapsed'],receipt_sha=sha(p),trace_sha=r['trace_sha']))
    complete=len(rows)==450
    refs={'fourroom_l3':dict(mean=96.,se=1.1),'pusht_l3':dict(mean=17.3,se=3.5),'pusht_l2':dict(mean=45.3,se=1.3)}
    for group in ('fourroom_l3','pusht_l3','pusht_l2'):
        subset=[r for r in rows if r['group']==group];perseed={s:dict(success=sum(r['success'] for r in subset if r['checkpoint_seed']==s),completed=sum(r['checkpoint_seed']==s for r in subset),planned=50) for s in (42,43,44)}
        g=dict(per_seed=perseed,completed=len(subset),planned=150,paper_reference=refs[group],success=sum(r['success'] for r in subset),ci95=None)
        if len(subset)==150:
            cluster_ids=sorted(set(r['source_episode'] for r in subset))
            hits=np.array([sum(r['success'] for r in subset if r['source_episode']==c) for c in cluster_ids]);counts=np.array([sum(r['source_episode']==c for r in subset) for c in cluster_ids])
            pick=rng.integers(len(cluster_ids),size=(10000,len(cluster_ids)));boot=100*hits[pick].sum(1)/counts[pick].sum(1)
            sr=np.array([100*v['success']/50 for v in perseed.values()])
            g.update(rate=100*g['success']/150,seed_mean=float(sr.mean()),seed_se=float(sr.std(ddof=1)/math.sqrt(3)),ci95=np.percentile(boot,[2.5,97.5]).tolist(),n_clusters=len(cluster_ids),cluster_sizes=dict(zip(cluster_ids,counts.tolist())))
        groups[group]=g
    write(ROOT/'RESULTS.json',dict(updated=now(),complete=complete,completed=len(rows),planned=450,groups=groups,stats='10000 source-episode cluster bootstrap; seed20261123; within cluster retain windows and all fixed models',new_training=0,automatic_next_stage=False))
    with (ROOT/'RESULTS.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['group','checkpoint_seed','task','source_episode','success','steps','seconds','receipt_sha','trace_sha']);w.writeheader();w.writerows(rows)
    text=['# E043相关H-JEPA基线复现结果','',f'更新时间：{now()}。完整：{complete}；{len(rows)}/450。无自动SHSE/下一阶段。','','|配置|42|43|44|总体|模型均值±SE|论文参考|','|---|---|---|---|---|---|---|']
    for k,g in groups.items():
        cells=[f"{v['success']}/{v['completed']}" for v in g['per_seed'].values()]
        value=f"{g['seed_mean']:.2f}±{g['seed_se']:.2f}%" if 'seed_mean' in g else '未完成'
        text.append('|'+ '|'.join([k,*cells,f"{g['success']}/{g['completed']}",value,f"{g['paper_reference']['mean']}±{g['paper_reference']['se']}%"] )+'|')
    text+=['','环境seed为预定补充：FourRoom任务元数据生成seed、Push-T42+task；保留原文件，沿官方状态/goal恢复和步数/规划配置。任务级新进程、chunk1求解器seed=model+task，论文原始chunk未知；非逐轨迹精确论文复现。Push-T50窗口来自21源episode，区间按源episode聚类。不得把工程失败/未完成当模型失败。','', '此文件为自动事实汇总，最终机制/路线判断须研究复核。没有SHSE结果、没有重新训练，无部署加速声明。']
    (ROOT/'RESULTS.md').write_text('\n'.join(text)+'\n')
    (ROOT/'RESEARCH_DECISION.md').write_text('# E043研究复核状态\n\n'+('450正式回合完整，等待用户请求后的科学复核；不自动运行SHSE。' if complete else '尚未完成，不据中期成功率改变配置/任务/预算。')+'\n')
    print('report',len(rows),complete)
if __name__=='__main__':main()
