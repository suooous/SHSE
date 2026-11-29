"""Capture official initialized tasks before any planner call."""
import copy,os,random,sys
from pathlib import Path
from io_utils import *
class Captured(Exception):pass
class NoPlan:
    seed=None
    def set_env(self,env):pass
    def reset(self):pass
    def get_action(self,*a,**kw):raise AssertionError('bank must not plan')

def config(seed=42):
    pe,_=runtime_imports();cfg=pe.load_eval_config('ant_l3')
    cfg.seed=seed;cfg.world.num_envs=1;cfg.world.max_episode_steps=700
    cfg.policy=str(ROOT/'assets'/f'seed{seed}'/'ant_hjepa_l3_object.ckpt')
    return cfg

def stable_renderer(world):
    raw=world.envs.unwrapped.envs[0].unwrapped
    old=getattr(raw,'custom_renderer',None)
    if old is not None:old.close();raw.custom_renderer=None
    raw.model.vis.quality.offsamples=0
    raw.initialize_renderer()
    assert raw.custom_renderer._mjr_context.offSamples==0

def close(world):
    for env in world.envs.unwrapped.envs:
        raw=env.unwrapped;renderer=getattr(raw,'custom_renderer',None)
        if renderer is not None:renderer.close();raw.custom_renderer=None
    world.close()

def generate(root,task,destination):
    import numpy as np,torch
    from omegaconf import OmegaConf
    import physics
    pe,swm=runtime_imports();seed=root+task;seeds_all(seed);cfg=config()
    world=swm.World(**OmegaConf.to_container(cfg.world,resolve=True),image_shape=(64,64),verbose=0)
    stable_renderer(world);world.set_policy(NoPlan());objects=[]
    for obj in physics.chain(world.envs.unwrapped.envs[0]):
        for key in ('action_space','observation_space'):
            sp=getattr(obj,key,None)
            if sp is not None and all(sp is not x for x in objects):sp.seed(seed);objects.append(sp)
    reset=world.reset
    def seeded_reset(seed=None,options=None):return reset(seed=root+task,options=options)
    world.reset=seeded_reset
    actions=[];actionspace=world.envs.unwrapped.envs[0].action_space;sample=actionspace.sample
    def sampled(*a,**kw):
        out=sample(*a,**kw);actions.append(np.asarray(out).copy());return out
    actionspace.sample=sampled
    neutral={};orig=world._apply_xy_neutral_eval_state
    neutral_action_start=[]
    def record(init,goal,*a):
        neutral_action_start.append(len(actions));orig(init,goal,*a);neutral.update(init=copy.deepcopy(init),goal=copy.deepcopy(goal))
    world._apply_xy_neutral_eval_state=record
    payload=load(ROOT/'assets/tasks.pt');chunk={**payload,'data':[payload['data'][task]],'episodes_idx':[task]}
    result={}
    def capture():
        result.update(environment=physics.env_capture(world),neutral=neutral,sampled_actions=np.asarray(actions),settle_actions=np.asarray(actions[neutral_action_start[0]:]),
                      reset_sampled_actions=np.asarray(actions[:neutral_action_start[0]]),
                      global_rng=dict(python=random.getstate(),numpy=np.random.get_state(),torch_cpu=torch.get_rng_state()),
                      world_state=cpu(world.states),root=root,task=task,seed=seed,task_sha256=sha(ROOT/'assets/tasks.pt'),
                      environment_rng_schema='numpy Generators and space Generators in wrapper chain')
        raise Captured()
    world.step=capture
    try:
        world.evaluate_from_dataset(None,episodes_idx=None,start_steps=None,load_eval_trajs_path=chunk,goal_offset_steps=cfg.eval.goal_offset_steps,eval_budget=350,
            callables=OmegaConf.to_container(cfg.eval.callables,resolve=True),start_state_mode='xy_neutral',goal_state_mode='xy_neutral')
    except Captured:pass
    finally:close(world)
    assert len(result['settle_actions'])==10, len(result['settle_actions'])
    result['content_hash']=digest(result);save(destination,result)
    return dict(path=str(destination),sha256=sha(destination),content_hash=result['content_hash'],settle_steps=15,action_samples=len(actions),root=root,task=task,seed=seed)

def main():
    verify();root=int(sys.argv[1]);task=int(sys.argv[2]);out=Path(sys.argv[3]);assert not out.exists()
    write(out.with_suffix('.json'),generate(root,task,out))
if __name__=='__main__':main()
