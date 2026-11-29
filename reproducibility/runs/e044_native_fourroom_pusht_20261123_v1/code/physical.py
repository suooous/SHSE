import copy
from io_utils import cpu
def physical(world):
    """Diagnostic state with RNG. Not fed to the policy or used to resume."""
    import numpy as np
    e=world.envs.unwrapped.envs[0].unwrapped
    out={'np_random':copy.deepcopy(e.np_random.bit_generator.state)}
    if hasattr(e,'agent_position'):
        for k in ('agent_position','target_position','distractor_positions','_n_active','closed_door','_distractor_goals','_distractor_phase','_distractor_steps_since_phase_switch','_distractor_steps_since_teleport'):
            if hasattr(e,k):out[k]=cpu(getattr(e,k))
        c=getattr(e,'_distractor_controller',None)
        if c is not None:out['controller']={k:cpu(v) if k!='rng' else copy.deepcopy(v.bit_generator.state) for k,v in vars(c).items() if k!='cfg'}
    else:
        out['bodies']=[dict(position=list(b.position),velocity=list(b.velocity),angle=b.angle,angular_velocity=b.angular_velocity,force=list(b.force),torque=b.torque) for b in (e.agent,e.block)]
        out['goal_state']=cpu(e.goal_state)
        out['rng']=copy.deepcopy(e.rng.bit_generator.state)
    if 'bodies' in out:
        for body in out['bodies']:
            assert all(np.isfinite(np.asarray(v)).all() for v in body.values()),'nonfinite physical body'
    else:
        for name in ('agent_position','target_position'):
            assert np.isfinite(np.asarray(out[name])).all(),('nonfinite active state',name)
        d=np.asarray(out['distractor_positions']);n=int(out['_n_active'])
        assert np.isfinite(d[:n]).all() and np.isnan(d[n:]).all(),'invalid distractor active mask'
    return out

