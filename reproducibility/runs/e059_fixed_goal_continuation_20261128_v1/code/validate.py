"""CPU acceptance of saved engineering evidence, not a scientific efficacy test."""
from io_utils import *


def main():
    verify();jobs=read(ROOT/'JOBS.json');rows=[]
    for key in read(ROOT/'ENGINEERING_JOBS.json'):
        job=jobs[key];path=ROOT/('errors' if job.get('stop_gate') else 'done')/f'{key}.json'
        row=read(path);assert row==read(Path(row['attempt'])/'result.json') and row['job']==job
        assert row['interaction_steps']<=job['interaction_steps_cap']
        if job.get('stop_gate'):
            assert not row['complete'] and row['interaction_steps']==6 and 'STOP partial gate' in row['error']
            assert list((Path(row['attempt'])/'trajectories').glob('*.pt'))
            rows.append(dict(key=key,stop_partial_saved=True,steps=6));continue
        assert row['complete'] and row['error'] is None and set(row['branches'])=={'H2T','H2F','H2R'}
        checks=row['checks']
        for name in ('original_plan_pool_bound','source_observation_restored','native_archive_identity','original_g3_identity',
                     'prefix_observations_equal','h2_shared_prefix'):
            assert checks[name],(key,name)
        assert checks['prefix_actions_maxdiff']==0 and checks['prefix_states_maxdiff']<=1e-10
        if not checks.get('prefix_absorbed'):
            for name in ('refresh_physical_unchanged','warm_contains_original_winner','F_warm_goal_horizon_and_fresh_optimizer',
                         'all_L1_initial_paired','all_branch_contexts_isolated','H2T_observations_equal','H2R_observations_equal'):
                assert checks[name],(key,name)
            if job.get('repeat'):
                for branch in ('H2F','H2T'):
                    assert checks[branch+'_repeat_plan_maxdiff']<=1e-5 and checks[branch+'_repeat_prediction_maxdiff']<=1e-5
                    assert checks[branch+'_repeat_actions_maxdiff']==0 and checks[branch+'_repeat_states_maxdiff']<=1e-10
                    assert checks[branch+'_repeat_observations_equal']
        assert len({b['progress10'] for b in row['branches'].values()})==1
        rows.append(dict(key=key,steps=row['interaction_steps'],checks=checks))
    assert read(ROOT/'ENGINEERING_EXITED.json')['failure'] is None
    used=sum(read(p)['interaction_steps'] for p in (ROOT/'attempts').glob('*/*/result.json'))
    assert used<=1500
    result=dict(updated=now(),passed=True,engineering_jobs=len(rows),checks=rows,interaction_steps=used,
        code_manifest_sha256=sha(ROOT/'CODE_MANIFEST.json'),protocol_manifest_sha256=sha(ROOT/'PROTOCOL_MANIFEST.json'),
        caution='main-agent deterministic checks; independent review required separately before formal')
    write(ROOT/'ENGINEERING_VALIDATION.json',result)
    (ROOT/'ENGINEERING_VALIDATION.md').write_text('# E059工程验收\n\n'+json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print('Engineering evidence passed',len(rows),used)


if __name__=='__main__':main()
