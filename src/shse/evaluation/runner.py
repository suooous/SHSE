"""Sequential, bounded evaluation with self-contained assets and per-task receipts."""
import copy
import json
import os
from pathlib import Path
import random
import signal
import time
import traceback

from ..assets import RESOURCES, check, sha256


class SmokeComplete(Exception):
    pass


def serializable(value):
    if isinstance(value, dict):
        return {str(k): serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serializable(v) for v in value]
    if hasattr(value, "tolist"):
        return serializable(value.tolist())
    if isinstance(value, float) and not __import__("math").isfinite(value):
        return None
    return value


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(serializable(value), indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def seed_all(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def physical(world, environment):
    import numpy as np
    raw = world.envs.unwrapped.envs[0].unwrapped
    if environment == "antmaze":
        from .snapshots import raw_state
        return raw_state(world)[0]
    if environment == "fourroom":
        names = ("agent_position", "target_position", "distractor_positions", "_n_active", "closed_door",
                 "_distractor_goals", "_distractor_phase", "_distractor_steps_since_phase_switch",
                 "_distractor_steps_since_teleport")
        return {name: copy.deepcopy(getattr(raw, name)) for name in names if hasattr(raw, name)}
    return {"bodies": [{"position": list(body.position), "velocity": list(body.velocity),
                        "angle": body.angle, "angular_velocity": body.angular_velocity}
                       for body in (raw.agent, raw.block)], "goal_state": np.asarray(raw.goal_state).copy()}


def evaluate(plan):
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("HJEPA_HOME", plan["assets"])
    check(plan["assets"], plan["environment"], [plan["checkpoint_seed"]])
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("The published evaluation protocol requires a CUDA GPU. Saved-result inspection works on CPU.")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    from ..backbones.hjepa import modules
    from omegaconf import OmegaConf
    pe, swm = modules()
    env, seed = plan["environment"], plan["checkpoint_seed"]
    prefix = "ant" if env == "antmaze" else env
    checkpoint = Path(plan["assets"]) / f"models/{prefix}/{prefix}_hjepa_l3/seed{seed}/{prefix}_hjepa_l3_object.ckpt"
    cfg = OmegaConf.load(RESOURCES / f"{env}.yaml")
    cfg.seed = seed
    cfg.cache_dir = plan["assets"]
    cfg.policy = str(checkpoint)
    cfg.world.num_envs = 1
    cfg.world.max_episode_steps = 2 * plan["episode_budget"]
    seed_all(seed)
    model = pe.load_model(cfg)
    process = pe._build_eval_process_from_policy_normalizer(cfg, model=model)
    payload = torch.load(Path(plan["assets"]) / f"tasks/{env}.pt", map_location="cpu", weights_only=False)
    banks = torch.load(RESOURCES / "antmaze_initial_states.pt", map_location="cpu", weights_only=False) if env == "antmaze" else None
    output = Path(plan["output"])
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "plan.json", plan)
    for task in plan["tasks"]:
        destination = output / f"{env}_{plan['method']}_s{seed}_t{task:02d}"
        if destination.exists():
            raise FileExistsError(f"Refusing to overwrite {destination}; choose a new output directory.")
        result = run_task(plan, cfg, pe, swm, model, process, payload, banks, task, destination)
        print(f"{destination.name}: {result['status']}, {result['steps']} steps", flush=True)
        if result["status"] not in ("completed", "smoke_completed"):
            return 1
    return 0


def run_task(plan, cfg, pe, swm, model, process, payload, banks, task, destination):
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from torch.nn.attention import sdpa_kernel, SDPBackend
    from ..planner import SHSEPlanner
    from ..state import cpu, digest
    from .snapshots import env_restore

    destination.mkdir(parents=True)
    started = time.monotonic()
    env, seed = plan["environment"], plan["checkpoint_seed"]
    step, states, actions, flags, frames, inputs = 0, [], [], [], [], []
    boundary_inputs = {}
    result = {"environment": env, "method": plan["method"], "checkpoint_seed": seed,
              "task": task, "protocol": "paired-v41", "status": "failed", "success": False,
              "steps": 0, "error": None, "model_sha256": sha256(cfg.policy),
              "task_asset_sha256": sha256(Path(plan["assets"]) / f"tasks/{env}.pt"),
              "software": {"version": __import__("shse").__version__,
                           "planner_sha256": sha256(Path(__file__).parents[1] / "planner.py"),
                           "runner_sha256": sha256(__file__),
                           "protocol_config_sha256": sha256(RESOURCES / f"{env}.yaml")}}
    world = graph = None
    old_alarm_handler = signal.getsignal(signal.SIGALRM)
    old_term_handler = signal.getsignal(signal.SIGTERM)

    def stop(*args):
        raise InterruptedError("Evaluation interrupted or per-task wall-clock limit reached.")

    signal.signal(signal.SIGALRM, stop)
    signal.signal(signal.SIGTERM, stop)
    signal.alarm(plan["max_seconds"])
    try:
        seed_all(seed + task if env == "antmaze" else seed)
        policy = pe._build_policy(cfg, process, {key: pe.img_transform(cfg) for key in ("pixels", "goal")}, model=model)
        for solver in policy.solver.level_solvers.values():
            solver.torch_gen.manual_seed(seed + task)
        image_shape = (64, 64) if env == "antmaze" else (224, 224)
        world = swm.World(**OmegaConf.to_container(cfg.world, resolve=True), image_shape=image_shape, verbose=0)
        if env == "antmaze":
            raw = world.envs.unwrapped.envs[0].unwrapped
            renderer = getattr(raw, "custom_renderer", None)
            if renderer is not None:
                renderer.close()
                raw.custom_renderer = None
            raw.model.vis.quality.offsamples = 0
            raw.initialize_renderer()
            from ..graphics import renderer_info
            graphics = renderer_info()
            result["graphics"] = graphics
            if "NVIDIA" not in graphics["vendor"]:
                result["protocol"] = "software-rendering-deviation"
            if "NVIDIA" not in graphics["vendor"] and not os.getenv("SHSE_ALLOW_SOFTWARE_RENDERING"):
                raise RuntimeError("AntMaze requires NVIDIA EGL for the historical protocol; install the matching NVIDIA EGL driver. See docs/INSTALL.md. Software rendering requires explicit SHSE_ALLOW_SOFTWARE_RENDERING=1 and is a protocol deviation.")
        world.set_policy(policy)
        chunk = {**payload, "data": [copy.deepcopy(payload["data"][task])],
                 "episodes_idx": [payload["episodes_idx"][task]]}
        if env != "antmaze":
            environment_seed = int(payload["task_info"]["tasks"][task]["seed"]) if env == "fourroom" else 42 + task
            chunk["columns"] = list(payload["columns"]) + ["seed"]
            chunk["data"][0]["seed"] = torch.full((len(chunk["data"][0]["pixels"]),), environment_seed, dtype=torch.int64)
            original_reset = world.reset

            def reset(seed=None, options=None):
                values = np.asarray(seed).reshape(-1).tolist() if seed is not None else [environment_seed]
                if values != [environment_seed]:
                    raise RuntimeError("Environment seed differs from the released task identity.")
                return original_reset(seed=values, options=options)

            world.reset = reset
        else:
            bank = banks[task]

            def neutral(initial, goal, *args):
                initial.clear()
                initial.update(copy.deepcopy(bank["neutral"]["init"]))
                goal.clear()
                goal.update(copy.deepcopy(bank["neutral"]["goal"]))

            world._apply_xy_neutral_eval_state = neutral
        graph = SHSEPlanner(policy, plan["method"])
        original_action, original_step = policy.get_action, world.step

        def action(info, **kwargs):
            if (Path(plan["output"]) / "STOP").exists():
                raise InterruptedError("STOP file detected")
            graph.observe(step, any(value[0] for value in flags))
            inputs.append(digest(info))
            if step in (0, 5, 10):
                boundary_inputs[step] = cpu(info)
            value = original_action(info, **kwargs)
            actions.append(np.asarray(value).copy())
            return value

        def physical_step():
            nonlocal step
            if step == 0:
                if env == "antmaze":
                    policy.reset()
                    env_restore(world, bank["environment"])
                    world.states = copy.deepcopy(bank["world_state"])
                    world.envs.unwrapped._autoreset_envs = np.zeros(1, dtype=bool)
                    world.terminateds = np.zeros(1, dtype=bool)
                    world.truncateds = np.zeros(1, dtype=bool)
                    seed_all(seed + task)
                states.append(physical(world, env))
            original_step()
            step += 1
            states.append(physical(world, env))
            flags.append([bool(world.terminateds[0]), bool(world.truncateds[0])])
            if plan["record_video"]:
                frames.append(np.asarray(world.infos["pixels"])[0, -1].copy())
            write_json(destination / "progress.json", {"step": step, "elapsed_seconds": time.monotonic() - started})
            if plan["max_steps"] and step >= plan["max_steps"]:
                raise SmokeComplete()

        policy.get_action, world.step = action, physical_step
        write_json(destination / "config.json", OmegaConf.to_container(cfg, resolve=True))
        mode = "xy_neutral" if env == "antmaze" else "dataset_full"
        with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH):
            metrics = world.evaluate_from_dataset(
                None, episodes_idx=None, start_steps=None, load_eval_trajs_path=chunk,
                goal_offset_steps=cfg.eval.goal_offset_steps, eval_budget=plan["episode_budget"],
                callables=OmegaConf.to_container(cfg.eval.callables, resolve=True), process=process,
                start_state_mode=mode, goal_state_mode=mode)
        result.update(status="completed", metrics=metrics)
    except SmokeComplete:
        result["status"] = "smoke_completed"
    except (Exception, KeyboardInterrupt) as error:
        result["error"] = repr(error)
        traceback.print_exc()
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_alarm_handler)
        signal.signal(signal.SIGTERM, old_term_handler)
        torch.save(boundary_inputs, destination / "policy_inputs.pt")
        torch.save({"states": cpu(states), "actions": cpu(actions), "flags": flags,
                    "input_hashes": inputs}, destination / "trajectory.pt")
        if graph is not None:
            torch.save(cpu(graph.events), destination / "events.pt")
            result.update(side_calls=graph.side_calls, native_seconds=graph.native_seconds,
                          side_seconds=graph.side_seconds,
                          side_restored=all(e["side_restored"] for e in graph.events if e["side_computed"]))
            graph.close()
        if world is not None:
            for environment in world.envs.unwrapped.envs:
                renderer = getattr(environment.unwrapped, "custom_renderer", None)
                if renderer is not None:
                    renderer.close()
                    environment.unwrapped.custom_renderer = None
            world.close()
        if frames:
            np.savez_compressed(destination / "observations.npz", frames=np.asarray(frames))
            from ..visualization.video import observation_video
            try:
                observation_video(np.asarray(frames), destination / "rollout.mp4", fps=20)
            except Exception as error:
                result.update(status="failed", video_error=repr(error))
        result.update(steps=step, success=any(value[0] for value in flags),
                      elapsed_seconds=time.monotonic() - started,
                      trajectory_sha256=sha256(destination / "trajectory.pt"),
                      runtime={"python": __import__("sys").version.split()[0], "torch": torch.__version__,
                               "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name()})
        write_json(destination / "result.json", result)
    return result
