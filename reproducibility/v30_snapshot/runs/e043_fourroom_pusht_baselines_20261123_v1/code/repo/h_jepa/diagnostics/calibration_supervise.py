"""Background orchestrator. Uses subprocesses only, never an LLM/API."""
import argparse
import fcntl
import os
import shutil
import subprocess
import time
import traceback
import numpy as np
import torch
from calibration_common import ROOT, REPO, PYTHON, read, write, sha, status, verify_manifest


def parallel(stage, jobs):
    status('STATUS','running',stage=stage,detail='Background Python supervision; no model API calls.')
    children=[]
    for gpu,script,args in jobs:
        log=(ROOT/'logs'/f'{stage}_gpu{gpu}.log').open('a')
        cmd=['bash',str(ROOT/'run.sh'),str(gpu),script,*args]
        child=subprocess.Popen(cmd,cwd=REPO,stdout=log,stderr=subprocess.STDOUT)
        children.append((child,log,gpu))
    write(ROOT/f'{stage}_processes.json',dict(children=[dict(pid=p.pid,gpu=g) for p,_,g in children]))
    # Polling here is ordinary Python, not agent/model inference.
    failed=[]
    while any(p.poll() is None for p,_,_ in children):
        time.sleep(10)
        for p,_,g in children:
            if p.poll() not in (None,0) and g not in failed:failed.append(g)
        # Let independent paired tasks finish; never advance a failed stage.
    for p,log,gpu in children:
        log.close()
        if p.returncode and gpu not in failed:failed.append(gpu)
    assert not failed, f'{stage} failed on GPUs {failed}; see logs; no automatic retry of correctness failures'


def validate_pilot():
    selection=read(ROOT/'selection.json')
    data=[torch.load(ROOT/'pilot'/sid/'dataset.pt',weights_only=False) for sid in selection['pilot_ids']]
    assert all(read(ROOT/'pilot'/sid/'COMPLETE.json')['passed'] for sid in selection['pilot_ids'])
    first=data[0];profile=first['cost_profile']
    for d in data:
        assert d['cost_profile']==profile,'Compute profile differs across devices'
        assert all(d['checks'].values())
    common=first['common'];pool=first['candidates']
    cap=common['initial_encoding_compute']['counted_flops']+common['initial_plan']['compute']['counted_flops']+common['feedback_encoding_compute']['counted_flops']+pool['counted_flops']
    for d in data:
        c=d['common']
        total=c['initial_encoding_compute']['counted_flops']+c['initial_plan']['compute']['counted_flops']+c['feedback_encoding_compute']['counted_flops']+d['candidates']['counted_flops']
        assert total==cap
    write(ROOT/'budget.json',dict(total_counted_flops=cap,profile=profile,
        candidate_scoring_flops=pool['scoring_compute']['counted_flops'],initial_iterations=30,
        reference_mid_iterations_per_restart=30,num_search_candidates=100,final_candidate_count=12,
        perturb_std_normalized_action=.15,
        scope='Registered dense/attention forward and backward FLOPs. Elementwise ops, transfers, sorting, simulator, rendering, and optimizer scalar work are not FLOP-complete; elapsed time is separately measured.',
        source='Three training-only pilot states, identical operation counts on G0/G1/G2.'))
    write(ROOT/'PILOT_VALIDATION.json',dict(passed=True,pilot_ids=selection['pilot_ids'],
        checks=first['checks'],compute_counts_identical=True,time=time.time()))
    # Pilot training data are identical protocol and can be reused, not counted twice.
    for sid in selection['pilot_ids']:
        dst=ROOT/'data'/sid
        if not dst.exists():shutil.copytree(ROOT/'pilot'/sid,dst)
        # Rewrite execution path metadata to the canonical data directory.
        d=torch.load(dst/'dataset.pt',weights_only=False)
        d['execution_paths']=[str(dst/f'candidate_{i:02d}.pt') for i in range(12)]
        torch.save(d,dst/'dataset.pt')


def freeze():
    assert not (ROOT/'FREEZE.json').exists()
    selection=read(ROOT/'selection.json')
    baseline=[]
    model_hashes={}
    for seed in (42,43,44):
        spec=ROOT/'models'/f'seed{seed}'/'selection.json'
        model_hashes[str(spec)]=sha(spec)
        for p in spec.parent.glob('*.pt'):model_hashes[str(p)]=sha(p)
    for row in selection['states']:
        if row['split']!='validation':continue
        d=torch.load(ROOT/'data'/row['id']/'dataset.pt',weights_only=False)
        baseline.append(float(d['actual_costs'][int(d['candidates']['model_costs'].argmin())]))
    # Balanced design: same states/checkpoints per task, so this is also task weighted.
    repeat_noise=max(torch.load(ROOT/'pilot'/sid/'dataset.pt',weights_only=False)['repeat_label_absolute_error']
                     for sid in selection['pilot_ids'])
    delta=max(.05*float(np.mean(baseline)),2*repeat_noise)
    write(ROOT/'FREEZE.json',dict(time=time.time(),model_hashes=model_hashes,
        budget_sha256=sha(ROOT/'budget.json'),selection_sha256=sha(ROOT/'selection.json'),
        minimum_meaningful_mse_reduction=delta,
        threshold_rule='max(5% of validation C mean actual MSE, twice maximum pilot repeat label error); engineering effect-size threshold, not calibrated physical reachability.',
        pilot_max_repeat_label_error=repeat_noise,
        full_task_gate='D_budget-C mean <= -delta, paired task-bootstrap upper CI < 0, same-candidate improvement, >=2/3 checkpoint directions favorable. Full-task study requires separate protocol; never auto-launch.',
        no_test_labels_seen=True))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--validate-pilot-only',action='store_true');args=ap.parse_args()
    if args.validate_pilot_only:
        validate_pilot();return
    lock=(ROOT/'supervisor.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        verify_manifest()
        assert (ROOT/'PILOT_VALIDATION.json').exists()
        marker=ROOT/'DEVELOPMENT_COMPLETE.json'
        if not marker.exists():
            parallel('development',[(g,'calibration_worker.py',['collect']) for g in range(3)])
            rows=[r for r in read(ROOT/'selection.json')['states'] if r['split']!='test']
            assert all((ROOT/'data'/r['id']/'COMPLETE.json').exists() for r in rows)
            write(marker,dict(states=len(rows),candidate_executions=len(rows)*12))
        if not (ROOT/'FREEZE.json').exists():
            parallel('train',[(g,'calibration_train.py',['--seed',str(42+g)]) for g in range(3)])
            freeze()
        else:
            for p,h in read(ROOT/'FREEZE.json')['model_hashes'].items():assert sha(p)==h
        parallel('test_collect',[(g,'calibration_worker.py',['collect','--split','test']) for g in range(3)])
        parallel('test_evaluate',[(g,'calibration_worker.py',['evaluate','--split','test']) for g in range(3)])
        parallel('rank_report',[(g,'calibration_rank_report.py',['--seed',str(42+g)]) for g in range(3)])
        from calibration_audit import audit
        audit()
        from calibration_report import report
        result=report('test');assert result['complete']
        verify_manifest()
        status('STATUS','local_complete',stage='local_results_ready',
               result=str(ROOT/'TEST_RESULTS.md'),full_task_gate=result.get('full_task_gate'),
               next='Review local results before any full-task experiment. No further GPU jobs are launched.')
    except BaseException as e:
        status('STATUS','needs_attention',error=repr(e),traceback=traceback.format_exc())
        raise


if __name__=='__main__':main()
