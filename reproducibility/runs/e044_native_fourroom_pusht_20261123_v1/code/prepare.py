from io_utils import *
import shutil,subprocess,json

def main():
    import numpy as np
    parent=W/'runs/e043_fourroom_pusht_baselines_20261123_v1';cfg=dict(models={},formal_max=450,formal_steps=58500,engineering_max_steps=2000,total_max_steps=60500,workers_per_gpu=4,storage_max_bytes=96*1024**3,free_reserve_bytes=128*1024**3,automatic_next_stage=False,public_code_commit='97054ecaff83e13839195ec4b92d74c08a0127c5')
    prov={};jobs={}
    for env,f in [('fourroom','fourroom/fourroom_tp35_cross2_goal75_n50_d1.pt'),('pusht','pusht/goal_offset_75_val.pt')]:
        p=ROOT/'code/repo/h_jepa/assets/eval_trajs'/f;data=load(p)
        assert len(data['data'])==50 and all('seed' not in e for e in data['data'])
        prov[env]=dict(original_sha=sha(p),source_episode_ids=list(data['episodes_idx']),n_source_episodes=len(set(data['episodes_idx'])),env_seed='None unchanged')
    for index,g in enumerate(('fourroom_l3','pusht_l3','pusht_l2')):
        env,lev=g.split('_');cfg['models'][g]={}
        for seed in (42,43,44):
            p=parent/'assets/ckpts'/env/f'{env}_hjepa_{lev}'/f'seed{seed}'/f'{env}_hjepa_{lev}_object.ckpt'
            assert p.exists() and (p.parent/'normalizer.pt').exists();cfg['models'][g][str(seed)]=str(p)
            key=f'F_{g}_s{seed}';ordinal=index*3+seed-42
            jobs[key]=dict(key=key,phase='formal',group=g,env=env,seed=seed,gpu=ordinal%2,planned_tasks=50)
        key=f'ENG_{g}_s42';jobs[key]=dict(key=key,phase='engineering',group=g,env=env,seed=42,gpu=index%2,planned_tasks=1)
    key='ENG_STOP_pusht_l3';jobs[key]=dict(key=key,phase='engineering',group='pusht_l3',env='pusht',seed=42,gpu=1,planned_tasks=1,stop_at=10)
    write(ROOT/'CONFIG_FROZEN.json',cfg);write(ROOT/'JOBS.json',jobs);write(ROOT/'TASK_PROVENANCE.json',prov)
    cp={str(p):sha(p) for p in (ROOT/'code').rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    assets={}
    for paths in cfg['models'].values():
        for path in paths.values():
            p=Path(path);assets[str(p)]=sha(p);assets[str(p.parent/'normalizer.pt')]=sha(p.parent/'normalizer.pt')
    write(ROOT/'CODE_MANIFEST.json',cp);write(ROOT/'ASSET_MANIFEST.json',assets)
    write(ROOT/'PROTOCOL_MANIFEST.json',{str(ROOT/f):sha(ROOT/f) for f in ('EXPERIMENT_DESIGN.md','JOBS.json','TASK_PROVENANCE.json','CONFIG_FROZEN.json')})
    print('prepared',len(jobs),'native jobs')
if __name__=='__main__':main()
