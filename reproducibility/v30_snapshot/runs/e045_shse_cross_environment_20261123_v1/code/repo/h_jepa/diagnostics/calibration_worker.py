"""One locked worker per physical GPU; durable state-level outputs."""
import argparse
import fcntl
import gc
import os
import time
import traceback
import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from calibration_common import ROOT, SEEDS, read, write, status, verify_manifest
from calibration_engine import (Meter, candidates, common_prefix, features, run_candidate,
    checked_restore, close_world, optimize, score, isolated_info)
from subgoal_phase1 import cpu, pe, metadata, save_torch, digest
from subgoal_phase2 import config
from subgoal_measure import make_world, action_env, execute


def profile(p, common):
    values = {}
    for h, info in ((1,common['c_info']), (2,common['initial_info'])):
        runs = [optimize(p, info, h, n, common['seed']+900) for n in (0,1)]
        base = runs[0]['compute']['counted_flops']
        unit = runs[1]['compute']['counted_flops'] - base
        assert unit > 0
        values[str(h)] = dict(final_forward=base, iteration_forward_backward=unit,
            operators=runs[1]['compute']['operators'])
    return values


def collect_state(cfg, model, row, pilot=False):
    out = ROOT / ('pilot' if pilot else 'data') / row['id']
    out.mkdir(exist_ok=True)
    if (out/'COMPLETE.json').exists():
        return read(out/'COMPLETE.json')
    payload = torch.load(ROOT/'states'/f'{row["id"]}.pt', weights_only=False)
    world, p = make_world(cfg,model,payload['snapshot'])
    started = time.monotonic()
    try:
        meta = metadata(world, model)
        assert meta['egl_device_path']['actual_egl_display_device_indices'] == [row['gpu']]
        assert meta['offSamples'] == 4
        assert all(m.temporal_window_size == 1 for m in model.jepas)
        # Freeze rendered observation and candidate bank before executing labels.
        # Restarting a renderer can change pixels slightly even for identical physics.
        bank_path=out/'candidate_bank.pt'
        if bank_path.exists():
            bank=torch.load(bank_path,weights_only=False);common=bank['common'];pool=bank['candidates']
        else:
            common = common_prefix(world,p,payload)
            pool = candidates(p,common['c_info'],30,common['seed']+100,common['chosen_actions'][1:].unsqueeze(0))
            save_torch(bank_path,dict(common=common,candidates=pool))
        x = features(p,common['c_info'],pool)
        labels=[]; execution_paths=[]
        for i,a in enumerate(pool['actions']):
            path=out/f'candidate_{i:02d}.pt'
            if path.exists():
                r=torch.load(path,weights_only=False)
                assert r['candidate_hash']==digest(a)
            else:
                r=run_candidate(world,p,common['mid_snapshot'],common['c_info'],a)
                r['candidate_hash']=digest(a);save_torch(path,r)
            labels.append(r['actual_mse']);execution_paths.append(str(path))
            print('CANDIDATE',row['id'],i,r['actual_mse'],flush=True)
        y=torch.tensor(labels)
        assert torch.isfinite(y).all() and len(pool['actions'])==12
        result=dict(selection=row,common=common,candidates=pool,features=x,actual_costs=y,
                    execution_paths=execution_paths,environment=meta)
        if pilot:
            # Independent same-action replay verifies restore, physics, and label reproducibility.
            original=torch.load(out/'candidate_00.pt',weights_only=False)
            replay=run_candidate(world,p,common['mid_snapshot'],common['c_info'],pool['actions'][0])
            save_torch(out/'candidate_00_replay.pt',replay)
            assert np.array_equal(original['execution']['integration'],replay['execution']['integration'])
            label_error=abs(original['actual_mse']-replay['actual_mse'])
            print('REPLAY_LABEL_ERROR',label_error,original['actual_mse'],replay['actual_mse'],flush=True)
            assert label_error<=max(1e-5,1e-3*abs(original['actual_mse'])), 'Rendering/encoding repeat error exceeds tolerance'
            # Re-generating from same allowed latent context must recover every candidate.
            again=candidates(p,common['c_info'],30,common['seed']+100,common['chosen_actions'][1:].unsqueeze(0))
            assert torch.equal(pool['actions'],again['actions'])
            assert torch.equal(pool['model_costs'],again['model_costs'])
            # B and C share initialization but use different isolated latent contexts.
            b=candidates(p,common['b_info'],30,common['seed']+100,common['chosen_actions'][1:].unsqueeze(0))
            assert b['initial_hashes']==pool['initial_hashes']
            assert set(common['b_info'])==set(common['c_info'])
            assert torch.equal(common['b_info']['pixels'],common['c_info']['pixels'])
            assert len(common['prefix']['actions'])==5
            result['cost_profile']=profile(p,common)
            result['repeat_label_absolute_error']=label_error
            result['checks']=dict(full_restore=True,exact_physics_replay=True,
                candidate_replay=True,paired_initialization=True,isolated_b_context=True,
                five_plus_five_deadline=True,frozen_world_model=not any(q.requires_grad for q in model.parameters()))
            assert all(result['checks'].values())
        save_torch(out/'dataset.pt',result)
        summary=dict(**row,passed=True,candidates=12,seconds=time.monotonic()-started,
                     terminated_candidates=sum(torch.load(path,weights_only=False)['terminated'] for path in execution_paths))
        if pilot: summary['checks']=result['checks'];summary['cost_profile']=result['cost_profile']
        write(out/'COMPLETE.json',summary)
        return summary
    finally:
        close_world(world)


def evaluate_state(cfg,model,row):
    from calibration_train import load_predictor
    out=ROOT/'eval'/row['id'];out.mkdir(exist_ok=True)
    if (out/'COMPLETE.json').exists():return
    data=torch.load(ROOT/'data'/row['id']/'dataset.pt',weights_only=False)
    payload=torch.load(ROOT/'states'/f'{row["id"]}.pt',weights_only=False)
    started=time.monotonic()
    world,p=make_world(cfg,model,payload['snapshot'])
    try:
        common=data['common']
        checked_restore(world,p,payload['snapshot'])
        replay_prefix=execute(world,action_env(p,common['chosen_actions'][:1].unsqueeze(0)))
        assert np.array_equal(common['prefix']['integration'],replay_prefix['integration'])
        assert common['b_context_hash']==digest(common['b_info']['embed_0'])
        ledger=read(ROOT/'budget.json')
        cap=ledger['total_counted_flops'];unit=ledger['profile']
        init_flops=common['initial_encoding_compute']['counted_flops']+common['initial_plan']['compute']['counted_flops']
        enc_flops=common['feedback_encoding_compute']['counted_flops']
        warm=common['chosen_actions'][1:].unsqueeze(0)
        selected=read(ROOT/'models'/f'seed{row["seed"]}'/'selection.json')['selected']
        predictor=load_predictor(row['seed'],selected)
        rows=[]
        # Randomized, fixed branch order within state; each execution restores the exact snapshot.
        arms=['A_prime','B_mechanism','C','D_same_candidates','A','B_budget','D_budget']
        np.random.default_rng(common['seed']+777).shuffle(arms)
        for arm in arms:
            path=out/f'{arm}.pt'
            if path.exists():
                rows.append(torch.load(path,weights_only=False)['row']);continue
            costs=0;cal_flops=0;cal_seconds=0.;search_iters=None
            if arm=='A_prime':
                info=common['c_info'];actions=common['chosen_actions'][1:]
                saved=common['mid_snapshot'];costs=init_flops
                chosen=None;pool=None
            elif arm=='A':
                info=common['initial_info'];saved=payload['snapshot']
                enc=common['initial_encoding_compute']['counted_flops']
                search_iters=int((cap-enc-unit['2']['final_forward'])//unit['2']['iteration_forward_backward'])
                pool=optimize(p,info,2,search_iters,common['seed'])
                chosen=int(pool['costs'].argmin());actions=pool['actions'][chosen]
                costs=enc+pool['compute']['counted_flops']
            else:
                info=common['b_info'] if arm.startswith('B_') else common['c_info']
                saved=common['mid_snapshot'];search_iters=30
                overhead=enc_flops if arm!='B_budget' else 0
                if arm in ('B_budget','D_budget'):
                    reserve=0
                    if arm=='D_budget':
                        # Shape-only calibrator cost; values are irrelevant to operation count.
                        with Meter() as cm:
                            predictor(data['features'])
                        reserve=cm.record['counted_flops']
                    fixed=2*unit['1']['final_forward']+ledger['candidate_scoring_flops']
                    search_iters=int((cap-init_flops-overhead-fixed-reserve)//(2*unit['1']['iteration_forward_backward']))
                    assert search_iters>=1
                if arm in ('C','D_same_candidates'):
                    pool=data['candidates']
                else:
                    pool=candidates(p,info,search_iters,common['seed']+100,warm)
                costs=init_flops+overhead+pool['counted_flops']
                if arm.startswith('D_'):
                    with Meter() as cm:
                        if selected['lambda']==0:
                            calibrated=pool['model_costs']
                        else:
                            x=features(p,info,pool)
                            residual=predictor(x)
                            calibrated=pool['model_costs']+selected['lambda']*residual
                    cal_flops=cm.record['counted_flops'];costs+=cal_flops
                    cal_seconds=cm.record['seconds']
                    chosen=int(calibrated.argmin())
                else:chosen=int(pool['model_costs'].argmin())
                actions=pool['actions'][chosen]
            if arm in ('C','D_same_candidates') or (arm=='D_budget' and torch.equal(pool['actions'],data['candidates']['actions'])):
                r=torch.load(data['execution_paths'][chosen],weights_only=False)
                assert r['candidate_hash']==digest(actions)
            else:
                r=run_candidate(world,p,saved,info,actions)
            total_steps=r['steps']+(0 if arm=='A' else 5)
            assert total_steps==10
            if arm in ('A','B_budget','C','D_budget'):
                assert costs<=cap, (arm,costs,cap)
            initial_seconds=common['initial_encoding_compute']['seconds']+common['initial_plan']['compute']['seconds']
            if arm=='A_prime':online_seconds=initial_seconds
            elif arm=='A':online_seconds=common['initial_encoding_compute']['seconds']+pool['compute']['seconds']
            else:
                online_seconds=initial_seconds+sum(t['compute']['seconds'] for t in pool['trials'])+pool['scoring_compute']['seconds']+cal_seconds
                if arm!='B_budget':online_seconds+=common['feedback_encoding_compute']['seconds']
            rr=dict(**row,arm=arm,actual_mse=r['actual_mse'],start_mse=common['start_mse'],
                    residual=r['actual_mse']/max(common['start_mse'],1e-12),
                    state_error=common['state_error'],selected_index=chosen,
                    counted_flops=costs,budget_cap=cap,unused_flops=cap-costs,
                    calibration_flops=cal_flops,search_iterations=search_iters,steps=total_steps,
                    online_component_seconds=online_seconds,
                    planning_timing_source='Per-operation CUDA-synchronized seconds in stored plans; reused plans are not retimed.',
                    terminated=r['terminated'] or (arm!='A' and bool(common['prefix']['done'].any())))
            save_torch(path,dict(row=rr,execution=r,plan=pool))
            rows.append(rr);print('EVAL',row['id'],arm,rr['actual_mse'],flush=True)
        write(out/'COMPLETE.json',dict(passed=True,rows=rows,seconds=time.monotonic()-started))
    finally:close_world(world)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['pilot','collect','evaluate'])
    ap.add_argument('--split',choices=['development','test'],default='development');args=ap.parse_args()
    gpu=int(os.environ['CUDA_VISIBLE_DEVICES'])
    lock=(ROOT/f'gpu{gpu}.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (ROOT/'manifest.json').exists():verify_manifest()
    selection=read(ROOT/'selection.json')
    rows=[r for r in selection['states'] if r['gpu']==gpu]
    if args.mode=='pilot':rows=[r for r in rows if r['id'] in selection['pilot_ids']]
    else:
        assert (ROOT/'PILOT_VALIDATION.json').exists()
        if args.split=='test':assert (ROOT/'FREEZE.json').exists()
        rows=[r for r in rows if (r['split']=='test')==(args.split=='test')]
    name=f'worker_gpu{gpu}'
    try:
        for seed in SEEDS:
            todo=[r for r in rows if r['seed']==seed]
            if not todo:continue
            cfg=config(seed);model=pe.load_model(cfg).eval().requires_grad_(False)
            for row in todo:
                status(name,'running',mode=args.mode,split=args.split,id=row['id'])
                with torch.enable_grad(),sdpa_kernel(SDPBackend.MATH):
                    if args.mode=='evaluate':evaluate_state(cfg,model,row)
                    else:collect_state(cfg,model,row,pilot=args.mode=='pilot')
                gc.collect();torch.cuda.empty_cache()
            del model;gc.collect();torch.cuda.empty_cache()
        status(name,'complete',mode=args.mode,split=args.split)
    except BaseException as e:
        status(name,'failed',mode=args.mode,error=repr(e),traceback=traceback.format_exc())
        raise


if __name__=='__main__':main()
