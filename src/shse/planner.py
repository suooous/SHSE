"""Short-horizon subgoal execution for a frozen three-level H-JEPA policy.

The native solve runs first. At an eligible window midpoint, a one-step L2
solve retains either the saved (SHSE-P) or refreshed (SHSE-R) upper target.
Every side solve restores optimizer initialization, random streams and buffers.
"""
import copy
import random
import time

import numpy as np
import torch

from .guidance import GuidanceSchedule, METHODS
from .state import cpu, digest


class SHSEPlanner:
    """Attach SHSE to an existing H-JEPA WorldModelPolicy.

    Call ``observe(physical_step, success)`` before each policy action. Use
    ``close()`` to remove the adapter; one adapter serves one episode.
    ``native`` retains the historical diagnostic side computation but always
    returns the native action. This preserves the reference computation path.
    """

    def __init__(self, policy, method="shse_p"):
        if method not in METHODS:
            raise ValueError(f"Unknown method {method!r}; choose {METHODS}.")
        self.policy = policy
        self.solver = policy.solver
        if set(self.solver.level_solvers) != {1, 2, 3}:
            raise ValueError("SHSE requires exactly three planning levels.")
        self.method = method
        self.schedule = GuidanceSchedule()
        self.events, self.calls, self.entries, self.encoded = [], [], {}, {}
        self.step, self.success, self.branch = 0, False, "native"
        self.pending = None
        self.native_seconds = self.side_seconds = 0.0
        self.side_calls = 0
        self.base_solve = self.solver.solve
        self.base_encode = self.solver._encode_all_levels
        self.child_solves = {}
        self.closed = False

        def encode(*args, **kwargs):
            value = self.base_encode(*args, **kwargs)
            key = kwargs.get("key", args[1] if len(args) > 1 else "pixels")
            self.encoded[key] = value
            return value

        self.solver._encode_all_levels = encode
        for level, solver in self.solver.level_solvers.items():
            self.child_solves[level] = solver.solve

            def child(*args, _fn=solver.solve, _solver=solver, **kwargs):
                info = args[0] if args else kwargs["info_dict"]
                output = _fn(*args, **kwargs)
                record = copy.deepcopy(_solver.solve_records[-1])
                self.entries[_solver.level] = {
                    "input": cpu(info), "output": cpu(output),
                    "horizon": kwargs.get("planning_horizon"), "record": record,
                }
                self.calls.append({"physical_step": self.step, "branch": self.branch,
                                   "level": _solver.level, "record": record})
                return output

            solver.solve = child
        self.solver.solve = self.solve

    def observe(self, step, success=False):
        self.step, self.success = int(step), bool(success)

    def close(self):
        """Restore wrapped methods. Safe to call more than once."""
        if not self.closed:
            self.solver.solve = self.base_solve
            self.solver._encode_all_levels = self.base_encode
            for level, method in self.child_solves.items():
                self.solver.level_solvers[level].solve = method
            self.closed = True

    def capture(self):
        solvers = {}
        for level, solver in self.solver.level_solvers.items():
            initial = getattr(solver, "init", None)
            solvers[level] = {
                "rng": solver.torch_gen.get_state().clone(), "init": initial,
                "init_value": None if initial is None else initial.detach().clone(),
                "records": list(solver.solve_records),
            }
        return {
            "solvers": solvers,
            "buffers": [{name: value.detach().clone() for name, value in model.named_buffers()}
                        for model in self.solver.level_models],
            "python": random.getstate(), "numpy": np.random.get_state(),
            "cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all(),
        }

    def restore(self, state):
        for level, saved in state["solvers"].items():
            solver = self.solver.level_solvers[level]
            solver.torch_gen.set_state(saved["rng"])
            if saved["init"] is None:
                if hasattr(solver, "init"):
                    delattr(solver, "init")
            else:
                solver.init = saved["init"]
                with torch.no_grad():
                    solver.init.copy_(saved["init_value"])
            solver.solve_records[:] = saved["records"]
        with torch.no_grad():
            for model, buffers in zip(self.solver.level_models, state["buffers"]):
                for name, value in model.named_buffers():
                    value.copy_(buffers[name])
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state_all(state["cuda"])

    def state_digest(self):
        return digest({
            "solvers": {level: {
                "rng": solver.torch_gen.get_state(), "init": getattr(solver, "init", None),
                "records": [{k: v for k, v in record.items() if "wall" not in k}
                            for record in solver.solve_records],
            } for level, solver in self.solver.level_solvers.items()},
            "buffers": [dict(model.named_buffers()) for model in self.solver.level_models],
            "python": random.getstate(), "numpy": np.random.get_state(),
            "cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all(),
        })

    def solve(self, info_dict, steps_taken, eval_budget):
        if int(steps_taken) != self.step:
            raise ValueError("observe() must receive the current physical step before solving.")
        self.entries, self.branch = {}, "native"
        started = time.monotonic()
        native = self.base_solve(info_dict, steps_taken, eval_budget)
        self.native_seconds += time.monotonic() - started
        entries = self.entries.copy()
        obs = self.encoded["pixels"]
        window = self.schedule.window_start(self.step)
        event = {"physical_step": self.step, "window_start": window, "deadline": window + 20,
                 "method": self.method, "eligible": False, "side_computed": False,
                 "side_restored": None, "selected": "native", "reason": "native"}
        generated = (all(level in entries for level in (1, 2, 3))
                     and entries[3]["horizon"] > 1
                     and entries[2]["horizon"] == entries[1]["horizon"] == 2)
        if generated:
            count = int(self.solver._level_plan_config(3).num_subgoals)
            upper = entries[3]["output"]["predictions"]["predicted_embed_0"]
            generated = 1 + count < upper.shape[1]
            if generated and not torch.equal(entries[2]["input"]["goal_embed_0"], upper[:, 1:1 + count]):
                raise RuntimeError("L2 guidance does not match the generated L3 anchor.")

        if self.step % 20 == 0:
            self.pending = None
            if generated and eval_budget - self.step >= 20 and not self.success:
                one = entries[1]
                device = next(self.solver.level_models[0].parameters()).device
                predicted = one["output"]["predictions"]["predicted_embed_0"].to(device).unsqueeze(1)
                with torch.no_grad():
                    projected, _ = self.solver.level_solvers[1].model._project_to_goal_space(
                        predicted, None, use_upper_space=True, dense=False, goal_level=2)
                if projected.shape[-2] != 2 or projected.shape[-1] != obs["embed_2"].shape[-1]:
                    raise RuntimeError("Unexpected cross-level projection shape.")
                self.pending = {"created": self.step, "deadline": self.step + 20,
                                "goal": cpu(entries[2]["input"]["goal_embed_0"]),
                                "goal_action": cpu(entries[2]["input"].get("goal_action"))}
                event.update(eligible=True, reason="created", committed_goal_hash=digest(self.pending["goal"]))
        elif self.step % 20 == 10:
            old, self.pending = self.pending, None
            if old is not None and generated and not self.success:
                if old["created"] != window or old["deadline"] != self.step + 10:
                    raise RuntimeError("Expired guidance window.")
                event.update(eligible=True, reason="midpoint", committed_goal_hash=digest(old["goal"]))
                before, state = self.state_digest(), self.capture()
                started, self.branch = time.monotonic(), "side"
                try:
                    upper_info = cpu(entries[2]["input"])
                    refreshed = self.method == "shse_r"
                    if not refreshed:
                        upper_info.update(goal_embed_0=old["goal"], goal_action=old["goal_action"])
                    upper_info.update(dense_upper_goal_projection=True,
                                      goal_embed_0_level=3, goal_embed_0_in_upper_space=True)
                    mid = self.solver.level_solvers[2].solve(
                        info_dict=upper_info, planning_horizon=1,
                        steps_taken=steps_taken, eval_budget=eval_budget)
                    low_info = cpu(entries[1]["input"])
                    low_info.update(goal_embed_0=cpu(mid["predictions"]["predicted_embed_0"][:, 1:2]),
                                    goal_action=cpu(mid["actions"][:, :1]),
                                    goal_embed_0_in_upper_space=True, goal_embed_0_level=2,
                                    dense_upper_goal_projection=False)
                    side = self.solver.level_solvers[1].solve(
                        info_dict=low_info, planning_horizon=2,
                        steps_taken=steps_taken, eval_budget=eval_budget)
                    event.update(side_goal_hash=digest(upper_info["goal_embed_0"]),
                                 side_target="new" if refreshed else "old", side_horizon=1,
                                 compute=[copy.deepcopy(self.entries[level]["record"]) for level in (2, 1)])
                finally:
                    self.side_seconds += time.monotonic() - started
                    self.restore(state)
                    self.branch = "native"
                if before != self.state_digest():
                    raise RuntimeError("Side search changed native planner state.")
                self.side_calls += 1
                event.update(side_computed=True, side_restored=True)
                if self.method != "native":
                    native = {"actions": side["actions"]}
                    event.update(selected="hold", branch="side")
            elif old is not None:
                event["reason"] = "native_terminal_or_skip"
        self.events.append(event)
        return native
