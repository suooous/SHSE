"""Create full simulator snapshots for the shared 50-task controlled bank."""
import argparse
import copy
import importlib.util
import os
from pathlib import Path
import sys

import numpy as np
import torch
from omegaconf import OmegaConf

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO/'h_jepa'))
import planning_eval as pe
import stable_worldmodel as swm
ROOT=Path('/data/wgh/hjepa-history/legacy/home_data/subgoal_stage2_20261023')
spec=importlib.util.spec_from_file_location('phase2_stage1_support',ROOT.parent/'subgoal_stage1_20261023/state_support.py')
support=importlib.util.module_from_spec(spec);spec.loader.exec_module(support)
PREVIOUS=ROOT.parent/'subgoal_stage1_20261023'

class Captured(Exception):pass
class DummyPolicy:
    def set_env(self,env):self.env=env
    def reset(self):pass
    def get_action(self,info,**kwargs):return np.zeros((1,8),dtype=np.float32)

def capture_task(cfg,payload,task):
    path=ROOT/'bank'/f'task_{task:03d}.pt'
    if path.exists():return
    p=DummyPolicy()
    world=swm.World(**OmegaConf.to_container(cfg.world,resolve=True),image_shape=(64,64),verbose=0)
    world.set_policy(p)
    old_step=world.step
    def stop_before_action():
        raw=world.envs.unwrapped.envs[0].unwrapped
        saved={'environment':support.env_capture(world)}
        full,q=support.raw_state(world)
        saved.update(integration=full,qpos_qvel=q,task=task,
                     pixels=np.asarray(world.infos['pixels']).copy(),
                     goal_pixels=np.asarray(world.infos['goal']).copy(),
                     start_xy=np.asarray(world.infos['xy']).copy(),
                     goal_xy=np.asarray(world.infos['goal_xy']).copy())
        if task in (0,5,9) and (PREVIOUS/'bank'/f'task_{task:02d}.pt').exists():
            known=torch.load(PREVIOUS/'bank'/f'task_{task:02d}.pt',weights_only=False)
            assert np.array_equal(full,known['environment']['integration']),f'task {task}: integration changed'
            assert np.array_equal(saved['pixels'],known['environment']['infos']['pixels']),f'task {task}: start image changed'
            assert np.array_equal(saved['goal_pixels'],known['environment']['infos']['goal']),f'task {task}: goal image changed'
            assert np.array_equal(saved['start_xy'],known['environment']['infos']['xy']),f'task {task}: start xy changed'
            assert np.array_equal(saved['goal_xy'],known['environment']['infos']['goal_xy']),f'task {task}: goal xy changed'
            saved['phase1_anchor_verified']=True
        else:saved['phase1_anchor_verified']=False
        support.save_torch(path,saved)
        raise Captured()
    world.step=stop_before_action
    item=copy.deepcopy(payload['data'][task])
    chunk={**payload,'data':[item],'episodes_idx':[payload.get('episodes_idx',list(range(50)))[task]]}
    try:
        world.evaluate_from_dataset(None,episodes_idx=None,start_steps=None,
            goal_offset_steps=int(cfg.eval.goal_offset_steps),eval_budget=1,
            callables=OmegaConf.to_container(cfg.eval.callables,resolve=True),
            load_eval_trajs_path=chunk,process={},
            start_state_mode='dataset_full',goal_state_mode='dataset_full')
    except Captured:pass
    else:raise RuntimeError('Expected full state capture before first action')
    finally:
        world.close()
    print('BANK_TASK_COMPLETE',task,flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--tasks',type=int,nargs='+',required=True);args=ap.parse_args()
    torch.set_num_threads(2)
    cfg=pe.load_eval_config('ant_l3');cfg.seed=42;cfg.world.num_envs=1;cfg.world.max_episode_steps=700;cfg.eval.num_eval=1
    cfg.eval.start_state_mode=cfg.eval.goal_state_mode='dataset_full'
    payload=torch.load(ROOT.parent/'validation_20261019/fixed_states.pt',map_location='cpu',weights_only=False)
    assert len(payload['data'])==50
    for task in args.tasks:capture_task(cfg,payload,task)

if __name__=='__main__':main()
