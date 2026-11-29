"""Resumable stage-three state workers, with validation before completion."""
import argparse
import fcntl
import gc
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from subgoal_phase1 import cpu, metadata, pe, save_json, save_torch
from subgoal_phase2 import config
from subgoal_measure import make_world
from subgoal_phase3_prepare import ROOT
from subgoal_phase3_engine import checked_restore, make_witness, run_branch


def branch_path(folder,level,kind,branch,rep):
    return folder/f'L{level+1}_{kind}_{branch}_rep{rep}.pt'


def run_state(cfg,model,selection):
    started=time.monotonic();gpu=int(os.environ['CUDA_VISIBLE_DEVICES'])
    assert gpu==selection['gpu']
    folder=ROOT/'results'/selection['id'];folder.mkdir(exist_ok=True)
    if (folder/'COMPLETE.json').exists():return
    payload=torch.load(ROOT/'states'/f"{selection['id']}.pt",weights_only=False)
    saved=cpu(payload['snapshot']);entries=payload['entries']
    for level in (1,2):saved['rng']['solvers'][level]=entries[level]['rng_before'].clone()
    world,p=make_world(cfg,model,saved)
    rows=[];witnesses=[]
    try:
        meta=metadata(world,model)
        assert meta['offSamples']==4 and meta['egl_device_path']['actual_egl_display_device_indices']==[gpu]
        assert {0:'26670bdd',3:'f87651a1'}[gpu] in meta['cuda_properties']
        save_json(folder/'environment.json',meta)
        checked_restore(world,p,saved)
        baseline={**payload['baseline_execution'],'actions':payload['baseline_actions']}
        for level in (1,2):
            target=entries[level]['input']['goal_embed_0']
            a_path=branch_path(folder,level,'generated','A',0)
            if not a_path.exists():
                result=run_branch(world,p,saved,entries,level,target,'A','generated',baseline)
                save_torch(a_path,result)
            a=torch.load(a_path,weights_only=False)
            witness_path=folder/f'L{level+1}_witness.pt'
            if not witness_path.exists():save_torch(witness_path,make_witness(world,p,saved,level,a))
            witness=torch.load(witness_path,weights_only=False)
            witnesses.append(dict(level=level,interface=f'L{level+1}->L{level}',**witness['metrics']))
            for rep in (0,1):
                # Reverse order on repetition 1 to reduce branch/order coupling.
                for kind in (('generated','reachable') if rep==0 else ('reachable','generated')):
                    target=entries[level]['input']['goal_embed_0'] if kind=='generated' else witness['target']
                    for branch in ('ABCD' if rep==0 else 'DCBA'):
                        path=branch_path(folder,level,kind,branch,rep)
                        if not path.exists():
                            result=run_branch(world,p,saved,entries,level,target,branch,kind,baseline)
                            save_torch(path,result)
                        else:result=torch.load(path,weights_only=False)
                        assert torch.equal(result['target'],target)
                        assert result['metrics']['steps']==(10 if level==1 else 20)
                        row=dict(id=selection['id'],seed=selection['seed'],task=selection['task'],step=selection['step'],
                            gpu=gpu,level=level,interface=f'L{level+1}->L{level}',kind=kind,branch=branch,repeat=rep,
                            **result['metrics'])
                        save_json(path.with_suffix('.json'),row);rows.append(row)
                        print('BRANCH',selection['id'],level,kind,branch,rep,
                              row['predicted_start_ratio'],row['actual_start_ratio'],flush=True)
        # Paired search budgets and retained-original objective checks.
        for level in (1,2):
            for kind in ('generated','reachable'):
                for rep in (0,1):
                    rs={r['branch']:r for r in rows if (r['level'],r['kind'],r['repeat'])==(level,kind,rep)}
                    for b in ('B','C'):
                        assert rs[b]['root_iterations']==2*rs['A']['root_iterations']
                        assert abs(rs[b]['root_original_mse']-rs['A']['predicted_mse'])<1e-7
                        assert rs[b]['predicted_mse']<=rs['A']['predicted_mse']+1e-7
                    assert abs(rs['D']['predicted_mse']-rs['A']['predicted_mse'])<1e-7
        assert len(rows)==32 and len(witnesses)==2
        save_json(folder/'COMPLETE.json',dict(selection=selection,rows=rows,witnesses=witnesses,
            passed=True,seconds=time.monotonic()-started,source_sha256=payload['source_sha256'],
            max_memory_gb=torch.cuda.max_memory_allocated()/2**30))
        print('STATE_COMPLETE',selection['id'],time.monotonic()-started,flush=True)
    finally:
        raw=world.envs.unwrapped.envs[0].unwrapped
        if raw.custom_renderer is not None:
            raw.custom_renderer.close();raw.custom_renderer=None
        world.close();del world,p
        gc.collect();torch.cuda.empty_cache()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--pilot',action='store_true');ap.add_argument('--id')
    args=ap.parse_args();gpu=int(os.environ['CUDA_VISIBLE_DEVICES'])
    lock=(ROOT/f'worker_gpu{gpu}.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    all_states=json.loads((ROOT/'selection.json').read_text())['states']
    states=[s for s in all_states if s['gpu']==gpu and (not args.pilot or s['pilot']) and (not args.id or s['id']==args.id)]
    if not args.pilot and not args.id:assert (ROOT/'PILOT_VALIDATION.json').exists(), 'Pilot gate required'
    states.sort(key=lambda s:(s['seed'],not s['pilot'],s['pilot_order'] if s['pilot'] else s['step'],s['task']))
    try:
        for seed in (42,43,44):
            todo=[s for s in states if s['seed']==seed and not (ROOT/'results'/s['id']/'COMPLETE.json').exists()]
            if not todo:continue
            cfg=config(seed);model=pe.load_model(cfg).eval().requires_grad_(False)
            assert all(m.temporal_window_size==1 for m in model.jepas)
            for selection in todo:
                save_json(ROOT/f'worker_gpu{gpu}.json',dict(status='running',id=selection['id'],pid=os.getpid(),time=time.time()))
                with torch.enable_grad(),sdpa_kernel(SDPBackend.MATH):run_state(cfg,model,selection)
            del model;gc.collect();torch.cuda.empty_cache()
        save_json(ROOT/f'worker_gpu{gpu}.json',dict(status='complete',mode='pilot' if args.pilot else 'all',pid=os.getpid(),time=time.time()))
    except BaseException as exc:
        save_json(ROOT/f'worker_gpu{gpu}.json',dict(status='failed',error=repr(exc),pid=os.getpid(),time=time.time()))
        raise


if __name__=='__main__':main()
