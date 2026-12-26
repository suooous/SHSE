"""Compare the public adapter against the frozen historical implementation."""
import importlib.util
from pathlib import Path
import random
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from shse.planner import SHSEPlanner
from shse.state import cpu, digest


def reference_class():
    helper = types.ModuleType("io_utils")
    helper.cpu, helper.digest = cpu, digest
    sys.modules["io_utils"] = helper
    spec = importlib.util.spec_from_file_location("reference_commitment", Path(__file__).parent / "fixtures/reference_commitment.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    del sys.modules["io_utils"]
    return module.Commitment


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.register_buffer("counter", torch.zeros(1))

    def _project_to_goal_space(self, value, *args, **kwargs):
        return value, None


class Child:
    def __init__(self, level, fail_side=False):
        self.level = level
        self.model = Model()
        self.torch_gen = torch.Generator().manual_seed(100 + level)
        self.solve_records = []
        self.init = torch.zeros(1)
        self.fail_side = fail_side

    def solve(self, info_dict, planning_horizon, **kwargs):
        if self.fail_side and self.level == 2 and planning_horizon == 1:
            self.init.add_(90)
            torch.rand(3, generator=self.torch_gen)
            raise RuntimeError("deliberate side failure")
        self.init = torch.rand(1, generator=self.torch_gen)
        self.model.counter.add_(1)
        random.random()
        np.random.rand()
        torch.rand(1)
        self.solve_records.append({"n_iters": 3, "level": self.level, "horizon": planning_horizon})
        target = info_dict.get("goal_embed_0", torch.zeros(1, 1, 2)).mean()
        predicted = torch.ones(1, 3 if self.level == 3 else 2, 2) * (self.init + target)
        return {"actions": torch.ones(1, 2, 2) * (self.init + target),
                "predictions": {"predicted_embed_0": predicted}}


class Solver:
    def __init__(self, fail_side=False, terminal=False):
        self.level_solvers = {level: Child(level, fail_side) for level in (1, 2, 3)}
        self.level_models = [s.model for s in self.level_solvers.values()]
        self.terminal = terminal

    def _encode_all_levels(self, info, key="pixels"):
        return {"embed_2": torch.zeros(1, 1, 2), "embed_3": torch.ones(1, 1, 2)}

    def _level_plan_config(self, level):
        return SimpleNamespace(num_subgoals=1)

    def solve(self, info, steps_taken, eval_budget):
        self._encode_all_levels(info)
        top = self.level_solvers[3].solve(info_dict={}, planning_horizon=1 if self.terminal else 5)
        mid = self.level_solvers[2].solve(info_dict={"goal_embed_0": top["predictions"]["predicted_embed_0"][:, 1:2]}, planning_horizon=2)
        return self.level_solvers[1].solve(info_dict={"goal_embed_0": mid["predictions"]["predicted_embed_0"][:, 1:2]}, planning_horizon=2)


def seed():
    random.seed(17)
    np.random.seed(17)
    torch.manual_seed(17)


@pytest.mark.parametrize("method,arm", [("native", "B"), ("shse_p", "FIXED"), ("shse_r", "N1")])
@pytest.mark.parametrize("terminal,success,budget", [(False, False, 350), (True, False, 350), (False, True, 350), (False, False, 15)])
def test_frozen_reference_equivalence(method, arm, terminal, success, budget):
    results = []
    for old in (True, False):
        seed()
        policy = SimpleNamespace(solver=Solver(terminal=terminal))
        adapter = reference_class()(policy, arm) if old else SHSEPlanner(policy, method)
        outputs = []
        for step in (0, 10, 20, 30):
            adapter.observe(step, success)
            outputs.append(cpu(policy.solver.solve({}, step, budget)))
        results.append((digest(outputs), adapter.state_digest(), adapter.side_calls,
                        [e["selected"] for e in adapter.events]))
    assert results[0] == results[1]


def test_exception_restores_state_and_detaches():
    seed()
    solver = Solver(fail_side=True)
    original = solver.solve
    adapter = SHSEPlanner(SimpleNamespace(solver=solver))
    adapter.observe(0)
    solver.solve({}, 0, 350)
    adapter.observe(10)
    # Compare state after native solve, before the failing side solve.
    expected = {}
    capture = adapter.capture

    def capture_and_record():
        expected["digest"] = adapter.state_digest()
        return capture()

    adapter.capture = capture_and_record
    with pytest.raises(RuntimeError, match="deliberate side failure"):
        solver.solve({}, 10, 350)
    assert adapter.state_digest() == expected["digest"]
    adapter.close()
    adapter.close()
    assert solver.solve == original


def test_observer_required():
    adapter = SHSEPlanner(SimpleNamespace(solver=Solver()))
    with pytest.raises(ValueError, match="observe"):
        adapter.solve({}, 10, 350)
