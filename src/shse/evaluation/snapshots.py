"""Restore published initial states, including wrapper and environment RNG state."""
import copy
import numpy as np
import mujoco
STATE=mujoco.mjtState.mjSTATE_INTEGRATION

def chain(env):
    while True:
        yield env
        if 'env' not in vars(env):
            break
        env = vars(env)['env']


def env_capture(world):
    env = world.envs.unwrapped.envs[0]
    raw = env.unwrapped
    integration = np.empty(mujoco.mj_stateSize(raw.model, STATE))
    mujoco.mj_getState(raw.model, raw.data, integration, STATE)
    wrappers = []
    for obj in chain(env):
        attrs = {}
        for key in ('buffers', '_elapsed_steps', '_step_counter', '_id', '_variations_watch',
                    '_current_direction', '_current_goal', '_current_goal_rendered',
                    '_current_goal_info', '_current_init_ij', '_current_goal_ij',
                    'cur_goal_xy', 'cur_goal_ij'):
            if key in vars(obj):
                attrs[key] = copy.deepcopy(vars(obj)[key])
        rngs = {key: copy.deepcopy(value.bit_generator.state)
                for key, value in vars(obj).items() if isinstance(value, np.random.Generator)}
        spaces = {}
        for key in ('action_space', 'observation_space'):
            space = vars(obj).get(key)
            if space is not None and getattr(space, '_np_random', None) is not None:
                spaces[key] = copy.deepcopy(space.np_random.bit_generator.state)
        wrappers.append({'type': type(obj).__qualname__, 'attrs': attrs, 'rngs': rngs, 'spaces': spaces})
    return {'integration': integration, 'model_body_pos': raw.model.body_pos.copy(),
            'model_site_pos': raw.model.site_pos.copy(), 'wrappers': wrappers,
            'infos': copy.deepcopy(world.infos)}


def env_restore(world, saved):
    env = world.envs.unwrapped.envs[0]
    raw = env.unwrapped
    raw.model.body_pos[:] = saved['model_body_pos']
    raw.model.site_pos[:] = saved['model_site_pos']
    current = list(chain(env))
    assert len(current) == len(saved['wrappers'])
    for obj, entry in zip(current, saved['wrappers']):
        assert type(obj).__qualname__ == entry['type']
        for key, value in entry['attrs'].items():
            setattr(obj, key, copy.deepcopy(value))
        for key, value in entry['rngs'].items():
            if not isinstance(vars(obj).get(key), np.random.Generator):
                setattr(obj, key, np.random.default_rng())
            vars(obj)[key].bit_generator.state = copy.deepcopy(value)
        for key, value in entry['spaces'].items():
            space = vars(obj)[key]
            space.seed(0)
            space.np_random.bit_generator.state = copy.deepcopy(value)
    mujoco.mj_setState(raw.model, raw.data, saved['integration'], STATE)
    mujoco.mj_forward(raw.model, raw.data)
    # mj_forward may refresh warmstart fields: retain the exact saved integration state.
    mujoco.mj_setState(raw.model, raw.data, saved['integration'], STATE)
    world.infos = copy.deepcopy(saved['infos'])


def raw_state(world):
    raw = world.envs.unwrapped.envs[0].unwrapped
    state = np.empty(mujoco.mj_stateSize(raw.model, STATE))
    mujoco.mj_getState(raw.model, raw.data, state, STATE)
    return state, np.r_[raw.data.qpos.copy(), raw.data.qvel.copy()]


