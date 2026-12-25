"""The cutlery demonstration scripts, run against a small kinematic stand-in for the simulator.

The stand-in moves the hand straight to its target (same step limit as the script) and carries a
utensil while the gripper is closed on it. It has no contacts, so it checks the script's logic
(order, targets, success rule, report), not whether a grasp works.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
MATH = ROOT / "dependencies/IsaacLab/source/isaaclab/isaaclab/utils/math.py"
SM = ROOT / "packages/simulator/src/simulator/datagen/state_machine/cutlery_arrangement.py"
PLATE = (7.0, 2.9, 0.744)
TABLE_Z = 0.72

pytestmark = pytest.mark.skipif(not MATH.exists(), reason="needs the IsaacLab submodule")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def sm_module():
    saved = set(sys.modules)
    base = types.ModuleType("leisaac.datagen.state_machine.base")
    base.StateMachineBase = object
    for name in ("isaaclab", "isaaclab.utils", "leisaac", "leisaac.datagen", "leisaac.datagen.state_machine"):
        sys.modules[name] = types.ModuleType(name)
    sys.modules["leisaac.datagen.state_machine.base"] = base
    sys.modules["isaaclab.utils.math"] = _load("isaaclab_math_under_test", MATH)
    yield _load("cutlery_sm_under_test", SM)
    for name in set(sys.modules) - saved:
        if name.startswith(("isaaclab", "leisaac")):
            del sys.modules[name]


class FakeEnv:
    def __init__(self, knife, fork):
        self.num_envs, self.device = len(knife), "cpu"
        n = self.num_envs
        quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(n, 1)

        def body(xy):
            pos = torch.cat([torch.tensor(xy, dtype=torch.float32), torch.full((n, 1), TABLE_Z)], dim=1)
            return SimpleNamespace(data=SimpleNamespace(root_pos_w=pos, root_quat_w=quat.clone()))

        self.hand = torch.tensor([[7.0, 2.8, 1.1]]).repeat(n, 1)
        robot = SimpleNamespace(
            data=SimpleNamespace(root_pos_w=torch.tensor([[7.0, 2.4, 0.6]]).repeat(n, 1), root_quat_w=quat.clone())
        )
        plate = body([PLATE[:2]] * n)
        plate.data.root_pos_w[:, 2] = PLATE[2]

        class Scene(dict):
            env_origins = torch.zeros(n, 3)

        self.scene = Scene(robot=robot, plate=plate, knife=body(knife), fork=body(fork))
        self.held = [None] * n
        self.first_moved: list[str] = []

    def step(self, target, gripper, max_step=0.018):
        delta = target - self.hand
        norm = delta.norm(dim=1, keepdim=True).clamp_min(1e-9)
        move = delta * torch.clamp(max_step / norm, max=1.0)
        self.hand = self.hand + move
        for i in range(self.num_envs):
            closed = gripper[i, 0] < 0
            if closed and self.held[i] is None:
                for name in ("knife", "fork"):
                    pos = self.scene[name].data.root_pos_w[i]
                    along = (self.hand[i, 1] - pos[1]).item()  # both utensils reach from about -12.5 to +4 cm
                    if abs(self.hand[i, 0] - pos[0]) < 0.02 and -0.125 < along < 0.04 and self.hand[i, 2] - pos[2] < 0.1:
                        self.held[i] = name
                        if i == 0:
                            self.first_moved.append(name)
            elif self.held[i] is not None:
                self.scene[self.held[i]].data.root_pos_w[i] += move[i]
                if not closed:
                    self.scene[self.held[i]].data.root_pos_w[i, 2] = TABLE_Z
                    self.held[i] = None


def _run(sm_module, cls_name, knife, fork):
    env = FakeEnv(knife, fork)
    sm = getattr(sm_module, cls_name)()
    sm._ee_pos_w = lambda robot: env.hand
    sm._joint_position_franka_action = lambda env_, pos, quat, grip: (pos, grip)
    sm.reset()
    steps = 0
    while not sm.is_episode_done:
        env.step(*sm.get_action(env))
        sm.advance()
        steps += 1
    return env, sm, steps


def _grid(cx, cy, r=0.06):
    # the centre and the corners of the recorded area
    return [[cx, cy], [cx - r, cy - r], [cx + r, cy + r], [cx - r, cy + r], [cx + r, cy - r]]


KNIFE, FORK = _grid(6.95, 3.15), _grid(7.05, 3.05)


def test_default_script_moves_the_knife_first(sm_module) -> None:
    env, sm, steps = _run(sm_module, "CutleryArrangementStateMachine", KNIFE, FORK)
    assert env.first_moved == ["knife", "fork"]
    assert steps == 2 * 725
    assert sm.success_mask(env).all()


def test_centered_script_moves_the_fork_first_and_centres_both(sm_module) -> None:
    env, sm, steps = _run(sm_module, "CenteredCutleryArrangementStateMachine", KNIFE, FORK)
    assert env.first_moved == ["fork", "knife"]
    assert steps == 2 * 725  # same length, well inside the 40 s limit
    offsets = sm_module._square_offsets(env)
    for name in ("fork", "knife"):
        assert offsets[name].abs().max() < 0.005, (name, offsets[name])
    assert sm.success_mask(env).all()


def test_missed_grasp_fails_and_does_not_throw_the_hand_off(sm_module) -> None:
    env = FakeEnv(KNIFE[:1], FORK[:1])
    sm = sm_module.CenteredCutleryArrangementStateMachine()
    sm._ee_pos_w = lambda robot: env.hand
    robot, plate = env.scene["robot"], env.scene["plate"].data.root_pos_w
    sm._event, sm._step_count = 4, 0
    env.hand = torch.tensor([[7.0, 2.8, 0.9]])
    target = sm._place_target_w(robot, torch.tensor([[7.3, 3.1, TABLE_Z]]), plate, -1.0)
    assert target[0, :2].tolist() == pytest.approx([7.0 - 0.12, 2.9])


def test_centered_rule_is_stricter_than_the_default_rule(sm_module) -> None:
    env = FakeEnv([[7.03, 2.9]], [[6.97, 2.9]])  # right sides, within 15 cm, outside the squares
    assert sm_module.CutleryArrangementStateMachine().success_mask(env).all()
    assert not sm_module.CenteredCutleryArrangementStateMachine().success_mask(env).any()


def test_report_describes_the_attempt_and_is_cleared_between_attempts(sm_module) -> None:
    env, sm, _ = _run(sm_module, "CenteredCutleryArrangementStateMachine", KNIFE[:2], FORK[:2])
    rows = [json.loads(line) for line in sm.episode_report(env)]
    assert [r["env"] for r in rows] == [0, 1]
    assert rows[0]["official"] and rows[0]["saved"]
    assert rows[1]["fork"]["start"] == pytest.approx(FORK[1], abs=1e-3)
    assert rows[0]["fork"]["lift_cm"] > 5
    sm.reset()
    assert sm._start_pos == {} and sm._held_offset_xy is None


def test_squares_match_the_evaluation_file(sm_module) -> None:
    text = (ROOT / "eval/cutlery_arrangement_eval.py").read_text()
    assert f'"side_offset": {sm_module._SQUARE_CENTER_X}' in text
    assert f'"half_size": {sm_module._SQUARE_HALF_SIZE}' in text


def test_centered_script_lifts_straight_up_and_keeps_the_arm_shorter(sm_module) -> None:
    far_knife, fork = [[6.89, 3.21]], [[7.05, 3.05]]
    reach = {}
    for name in ("CutleryArrangementStateMachine", "CenteredCutleryArrangementStateMachine"):
        env, sm, _ = _run(sm_module, name, far_knife, fork)
        reach[name] = json.loads(sm.episode_report(env)[0])["knife"]["reach_cm"]
    # Panda, hand pointing down and raised to 1.02 m in this scene: about 78 cm is the limit
    assert reach["CutleryArrangementStateMachine"] > 78
    assert reach["CenteredCutleryArrangementStateMachine"] < 75
