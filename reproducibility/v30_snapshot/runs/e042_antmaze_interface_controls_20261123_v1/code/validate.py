from io_utils import *
import numpy as np

def event_checks(events,arm,job):
    if arm not in ('A1','A2'):
        from legacy_validate import event_checks as old
        return old(events,arm,job)
    count=0
    for e in events:
        t=e['physical_step'];assert t%10==0 or t==345
        assert e['arm']==arm
        if not e['side_computed']:continue
        count+=1;assert t%20==10 and e['side_restored'] and e['selected']=='hold'
        assert e['deadline']==t+10 and e['goal_level']==2
        if arm=='A1':assert e['target_source']=='true_task_goal_embed2' and e['dense'] and e['side_levels']==[1]
        else:assert not e['dense'] and e['target_hash']==e['native_waypoint_hash'] and e['target_absolute_step']==t+10 and e['side_levels']==[2,1]
    return dict(side_calls=count)

def engineering():
    cfg=read(ROOT/'CONFIG.json');jobs=read(ROOT/'JOBS.json');rows={};checks=[]
    for k in read(ROOT/'ENGINEERING_JOBS.json'):
        j=jobs[k];r=read(ROOT/('errors' if j.get('stop_gate') else 'done')/f'{k}.json');rows[k]=r
        assert r['job']==j
        if j.get('stop_gate'):assert not r['complete'] and r['steps']==60 and 'signal' in r['error']
        else:assert r['complete'] and r['error'] is None and r['steps']==j.get('limit',350)
        tr=load(Path(r['attempt'])/'trajectory.pt');ev=load(Path(r['attempt'])/'COMMITMENT.pt')
        assert len(tr['actions'])==r['steps'] and len(tr['states'])==r['steps']+1
        c=event_checks(ev,j['arm'],j);assert c['side_calls']==r['side_calls']
        if j.get('reference_arm'):assert r['reference_exact'] is True
        if j['arm'] in ('A1','A2') and not j.get('stop_gate'):
            assert c['side_calls']>0,('no legal intervention',k)
            if j['arm']=='A1':assert r['semantic_checks'] and all(v['passed'] for v in r['semantic_checks'])
            else:
                graphs=[load(p)['local_goal_graph'] for p in (Path(r['attempt'])/'solves').glob('*.pt') if 'local_goal_graph' in load(p)]
                assert graphs and all(v['connected'] for v in graphs)
                assert any(v['gradient_norm']>0 and v['cost_spread']>0 for v in graphs)
        checks.append(dict(key=k,**c))
    for arm in ('A1','A2'):
        a=load(Path(rows[f'ENG_SHORT_{"A1_NATIVE_H1" if arm=="A1" else "A2_LOCAL_WAYPOINT"}_s42_t0_R2']['attempt'])/'trajectory.pt')
        b=load(Path(rows[f'ENG_REPEAT_{"A1_NATIVE_H1" if arm=="A1" else "A2_LOCAL_WAYPOINT"}_s42_t0']['attempt'])/'trajectory.pt')
        for f in ('states','actions','flags','input_hashes','solve_hashes','witness_hashes'):assert digest(a[f])==digest(b[f]),(arm,f)
    # Every load worker must be in a solver interval at a common instant on each GPU.
    overlaps={}
    for gpu in (0,1):
        selected=[r for r in rows.values() if r['job'].get('load_gate') and r['job']['gpu']==gpu];assert len(selected)==8
        endpoints=sorted({z for r in selected for ab in r['planning_intervals'] for z in ab})
        witness=next((t for t in endpoints if all(any(a<=t<b for a,b in r['planning_intervals']) for r in selected)),None)
        assert witness is not None,('8-worker simultaneous planning not witnessed',gpu)
        overlaps[str(gpu)]=witness
    used=sum(int(read(p)['steps'])+5 for p in (ROOT/'attempts').glob('*/*/result.json'));assert used==4910 and used<=5000
    loadrows=[r for r in rows.values() if r['job'].get('load_gate')]
    def elapsed(r):return __import__('datetime').datetime.fromisoformat(r['updated']).timestamp()-read(ROOT/'workers'/f"{next(k for k,v in rows.items() if v is r)}.json")['start_epoch']
    projection=1.5*300*350*max(elapsed(r)/r['steps'] for r in loadrows)/16
    assert projection<cfg['deadline_epoch']-time.time(),('wall projection',projection)
    def size(r):return sum(p.stat().st_size for p in Path(r['attempt']).rglob('*') if p.is_file())
    store=storage()+1.5*300*350*max(size(r)/r['steps'] for r in loadrows)
    assert store<cfg['max_storage_gib']*2**30,('storage projection',store/2**30)
    result=dict(passed=True,updated=now(),engineering_jobs=len(rows),physical_steps=used,checks=checks,full_historical_compatibility_both_gpus=True,repeat_exact_both_new_arms=True,side_restore=True,signal_partial_saved=True,load_simultaneous_planning_witness=overlaps,projected_formal_hours=projection/3600,projected_storage_gib=store/2**30)
    write(ROOT/'ENGINEERING_VALIDATION.json',result);(ROOT/'ENGINEERING_VALIDATION.md').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    return result
