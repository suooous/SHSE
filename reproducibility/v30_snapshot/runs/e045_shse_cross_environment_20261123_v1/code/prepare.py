from io_utils import *
import shutil,json

def main():
    pe,swm=runtime_imports();from omegaconf import OmegaConf
    parent=W/'runs/e043_fourroom_pusht_baselines_20261123_v1';jobs={};checks=[]
    for group in ('fourroom_l3','pusht_l3'):
        env=group.split('_')[0]
        for seed in (42,43,44):
            p=parent/'assets/ckpts'/env/f'{env}_hjepa_l3'/f'seed{seed}'/f'{env}_hjepa_l3_object.ckpt';m=load(p)
            levels=[m.get_level(l) for l in (1,2,3)];strides=[getattr(v,'temporal_stride',None) for v in levels]
            assert [strides[1],strides[2]]==[2,2],strides
            checks.append(dict(group=group,seed=seed,num_levels=m.num_levels,strides=strides,checkpoint_sha=sha(p),normalizer_sha=sha(p.parent/'normalizer.pt')));del m
            for arm in ('FIXED','N1'):
                for t in range(50):
                    key=f'F_{group}_{arm}_s{seed}_t{t:02d}';jobs[key]=dict(key=key,phase='formal',group=group,env=env,levels=3,seed=seed,task=t,arm=arm,log=True,gpu=t%2)
            for t in (0,1):
                for arm in ('B','FIXED','N1'):
                    key=f'ENG_{group}_{arm}_s{seed}_t{t:02d}';jobs[key]=dict(key=key,phase='engineering',group=group,env=env,levels=3,seed=seed,task=t,arm=arm,log=True,gpu=t%2)
    # Six B jobs then two method jobs per GPU reach the same 8worker barrier.
    for gpu in (0,1):
        keys=[k for k,j in jobs.items() if j['phase']=='engineering' and j['gpu']==gpu]
        chosen=[k for k in keys if jobs[k]['arm']=='B']+[k for k in keys if jobs[k]['arm']!='B'][:2]
        assert len(chosen)==8
        for k in chosen:jobs[k]['load_gate']=True
    key='ENG_STOP';jobs[key]=dict(key=key,phase='engineering',group='pusht_l3',env='pusht',levels=3,seed=42,task=0,arm='B',log=True,gpu=0,stop_at=10)
    write(ROOT/'JOBS.json',jobs);write(ROOT/'CPU_VALIDATION.json',dict(updated=now(),passed=True,models=checks,engineering_complete_episodes=36,engineering_planned_steps=5410,formal_episodes=600,formal_steps=90000))
    write(ROOT/'CONFIG_FROZEN.json',dict(formal_episodes=600,formal_steps=90000,engineering_max_steps=6000,workers_per_gpu=8,storage_max_bytes=160*1024**3,free_reserve_bytes=128*1024**3,automatic_next_stage=False))
    freeze()
    print('prepared',len(jobs),'jobs; 600 formal,36 full engineering+STOP;5410 engineering steps')

def freeze():
    write(ROOT/'CODE_MANIFEST.json',{str(p):sha(p) for p in (ROOT/'code').rglob('*') if p.is_file() and '__pycache__' not in p.parts})
    assets={}
    for x in read(ROOT/'CPU_VALIDATION.json')['models']:
        p=ROOT/'assets/ckpts'/x['group'].split('_')[0]/f"{x['group'].split('_')[0]}_hjepa_l3"/f"seed{x['seed']}"
        for f in p.iterdir():
            if f.is_file():assets[str(f.resolve())]=sha(f)
    for env in ('fourroom','pusht'):
        p=ROOT/'assets'/f'{env}_tasks_seeded.pt';assets[str(p.resolve())]=sha(p)
    write(ROOT/'ASSET_MANIFEST.json',assets)
    write(ROOT/'PROTOCOL_MANIFEST.json',{str(ROOT/f):sha(ROOT/f) for f in ('EXPERIMENT_DESIGN.md','JOBS.json','CONFIG_FROZEN.json','TASK_PROVENANCE.json')})
if __name__=='__main__':main()
