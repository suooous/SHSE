"""CPU-only task overlay, official config snapshot, and finite job generation."""
import copy,shutil
from io_utils import *
def main():
    import numpy as np,torch
    from omegaconf import OmegaConf
    original=W/'runtime/repo/h_jepa/assets/eval_trajs'
    sources={'fourroom':original/'fourroom/fourroom_tp35_cross2_goal75_n50_d1.pt','pusht':original/'pusht/goal_offset_75_val.pt'}
    expected={'fourroom':'c2942918f7f6484de3b58f26023a8a49349da8d4bc82bb293e7347699c5f52ba','pusht':'588e8db4a6be13e41f00b83332906ac91bc6fda8e3e211a06c8a31431b0d0742'}
    provenance={};jobs={}
    for env,p in sources.items():
        assert sha(p)==expected[env]
        payload=load(p);assert len(payload['data'])==50
        shutil.copy2(p,ROOT/'assets'/f'{env}_tasks_original.pt')
        seeded=copy.deepcopy(payload);seeded['columns']=list(payload['columns'])+['seed']
        seeds=[]
        for t,ep in enumerate(seeded['data']):
            assert 'seed' not in ep
            seed=int(payload['task_info']['tasks'][t]['seed']) if env=='fourroom' else 42+t
            seeds.append(seed);ep['seed']=torch.full((len(ep['pixels']),),seed,dtype=torch.int64)
            for k,v in payload['data'][t].items():assert digest(v)==digest(ep[k])
        assert len(set(seeds))==50
        save(ROOT/'assets'/f'{env}_tasks_seeded.pt',seeded)
        provenance[env]=dict(original_path=str(p),original_sha=sha(p),overlay_sha=sha(ROOT/'assets'/f'{env}_tasks_seeded.pt'),overlay_change='added seed column only; original fields byte-preserved',environment_seeds=seeds,source_episode_ids=list(payload['episodes_idx']),n_source_episodes=len(set(payload['episodes_idx'])))
    for group in ('fourroom_l3','pusht_l3','pusht_l2'):
        env,lev=group.split('_');levels=int(lev[1:])
        cfg=ROOT/'code/repo/h_jepa/config/eval'/f'{group}.yaml'
        (ROOT/'configs').mkdir(exist_ok=True);shutil.copy2(cfg,ROOT/'configs'/cfg.name)
        for seed in (42,43,44):
            for task in range(50):
                key=f'F_{group}_s{seed}_t{task:02d}'
                jobs[key]=dict(key=key,phase='formal',group=group,env=env,levels=levels,seed=seed,task=task,log=True,gpu=task%2)
        for log in (False,True):
            key=f'ENG_{group}_s42_t00_'+('ON' if log else 'OFF')
            jobs[key]=dict(key=key,phase='engineering',group=group,env=env,levels=levels,seed=42,task=0,log=log,gpu=0 if env=='fourroom' else 1)
    key='ENG_STOP_pusht_l3';jobs[key]=dict(key=key,phase='engineering',group='pusht_l3',env='pusht',levels=3,seed=42,task=0,log=True,gpu=1,stop_at=10)
    write(ROOT/'TASK_PROVENANCE.json',provenance);write(ROOT/'JOBS.json',jobs)
    print('prepared',len(jobs),'jobs; formal=450; engineering=7')
if __name__=='__main__':main()
