from io_utils import *
def main():
    import importlib.metadata as md,torch
    pe,swm=runtime_imports()
    checks=[]
    for group in ('fourroom_l3','pusht_l3','pusht_l2'):
        env,lev=group.split('_');levels=int(lev[1:])
        cfg=pe.load_eval_config(config_path=str(ROOT/'configs'/f'{group}.yaml'))
        for seed in (42,43,44):
            p=ROOT/'assets/ckpts'/env/f'{env}_hjepa_{lev}'/f'seed{seed}'/f'{env}_hjepa_{lev}_object.ckpt'
            m=load(p);assert m.num_levels==levels
            artifact=load(p.parent/'normalizer.pt');embedded=getattr(m,'normalizer_artifact',None)
            assert embedded is not None and digest(artifact)==digest(embedded),('normalizer mismatch',group,seed)
            cfg.policy=str(p);process=pe._build_eval_process_from_policy_normalizer(cfg,model=m)
            checks.append(dict(group=group,seed=seed,num_levels=m.num_levels,normalizer_exact=True,process_columns=list(process)))
            del m
    write(ROOT/'CPU_VALIDATION.json',dict(updated=now(),passed=True,checks=checks,dependencies={n:md.version(n) for n in ('torch','torchvision','numpy','pymunk','pygame','gymnasium','transformers','mujoco')}))
    for name,pattern in [('CODE_MANIFEST.json','code'),('ASSET_MANIFEST.json','assets'),('PROTOCOL_MANIFEST.json','configs')]:
        files=[p for p in (ROOT/pattern).rglob('*') if p.is_file() and not any(x in p.parts for x in ('__pycache__','.cache')) and p.suffix not in ('.download',)]
        if name=='PROTOCOL_MANIFEST.json':files += [ROOT/'EXPERIMENT_DESIGN.md',ROOT/'JOBS.json',ROOT/'TASK_PROVENANCE.json']
        write(ROOT/name,{str(p):sha(p) for p in files})
    print('CPU PASS',len(checks))
if __name__=='__main__':main()
