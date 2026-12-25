"""State machine for the Franka cutlery-arrangement task."""

from __future__ import annotations

import json
import math

import torch
from isaaclab.utils.math import (
    axis_angle_from_quat,
    matrix_from_quat,
    quat_apply,
    quat_from_euler_xyz,
    quat_inv,
    quat_mul,
)

from leisaac.datagen.state_machine.base import StateMachineBase

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------
_FORK_NAME = "fork"
_KNIFE_NAME = "knife"
_PLATE_NAME = "plate"
_EE_BODY_NAME = "panda_hand"
_FRANKA_ARM_JOINT_NAMES = (
    "panda_joint1",
    "panda_joint2",
    "panda_joint3",
    "panda_joint4",
    "panda_joint5",
    "panda_joint6",
    "panda_joint7",
)

_GRIPPER_OPEN = 1.0
_GRIPPER_CLOSE = -1.0

_MAX_CARTESIAN_DELTA = 0.018
_MAX_ROT_DELTA = 0.08
_IK_DLS_LAMBDA = 0.01

_HOVER_Z_OFFSET = 0.15
_GRASP_Z_OFFSET = 0.08
_LIFT_Z_OFFSET = 0.2
_RELEASE_Z_OFFSET = 0.09
_GRIPPER_DOWN_ROLL_W = math.pi
_GRIPPER_DOWN_PITCH_W = 0.0
_GRIPPER_DOWN_YAW_OFFSET_RANGE = (-0.15, 0.15)
# Grasp yaw bias (rad) on top of the object's world yaw, before the random
# jitter. Cutlery items are elongated, so π/2 closes the fingers across the
# short axis. Per-USD orientation correction lives in env_cfg's
# ``per_object_yaw_offset``.
_GRASP_YAW_OFFSET: float = math.pi / 2.0
# Horizontal retreat (m) toward the robot base applied to approach + grasp
# targets. Per-object so each cutlery item can be tuned independently
# (e.g. knife may grab better with no retreat than fork).
_GRASP_RETREAT_PER_OBJECT: dict[str, float] = {
    "fork": 0.025,
    "knife": 0.025,
}

_PLACE_OFFSET = 0.10

_SUCCESS_MAX_DIST_XY = 0.15

# Success squares of the evaluation file: centres 12 cm beside the plate along x
# (fork at -x, knife at +x), 10 cm wide.
_SQUARE_SIDE: dict[str, float] = {"fork": -1.0, "knife": +1.0}
_SQUARE_CENTER_X = 0.12
_SQUARE_HALF_SIZE = 0.05
# A held utensil sits a few centimetres from the hand; anything larger means the grasp missed.
_MAX_HELD_OFFSET = 0.11

_FRANKA_REST_JOINT_POS = {
    "panda_joint1": 0.0,
    "panda_joint2": -math.pi / 4.0,
    "panda_joint3": 0.0,
    "panda_joint4": -3.0 * math.pi / 4.0,
    "panda_joint5": 0.0,
    "panda_joint6": math.pi / 2.0,
    "panda_joint7": math.pi / 4.0,
    "panda_finger_joint1": 0.04,
    "panda_finger_joint2": 0.04,
}

# Pick order: fork first (place on +y / left of plate), then knife (place on -y / right)
_PICK_ORDER = (_KNIFE_NAME, _FORK_NAME)
_PLACE_X_SIGNS = (+1.0, -1.0)  # fork → +x of plate, knife → -x of plate

_PHASE_DURATIONS_PER_OBJECT = (180, 130, 20, 160, 170, 15, 50)
_PHASES_PER_OBJECT = len(_PHASE_DURATIONS_PER_OBJECT)


def _constant_gripper(num_envs: int, device: torch.device, value: float) -> torch.Tensor:
    return torch.full((num_envs, 1), value, device=device)


def _clamp_delta(delta: torch.Tensor, max_norm: float = _MAX_CARTESIAN_DELTA) -> torch.Tensor:
    norm = torch.linalg.norm(delta, dim=-1, keepdim=True).clamp_min(1e-6)
    scale = torch.clamp(max_norm / norm, max=1.0)
    return delta * scale


def _shortest_quat(quat: torch.Tensor) -> torch.Tensor:
    return torch.where(quat[:, 0:1] < 0.0, -quat, quat)


def _retreat_xy_toward(
    target_pos_w: torch.Tensor,
    anchor_pos_w: torch.Tensor,
    distance: float,
) -> torch.Tensor:
    """Pull ``target_pos_w`` xy toward ``anchor_pos_w`` by ``distance`` metres."""
    out = target_pos_w.clone()
    delta_xy = out[:, :2] - anchor_pos_w[:, :2]
    norm = torch.linalg.norm(delta_xy, dim=-1, keepdim=True).clamp_min(1e-6)
    out[:, :2] -= distance * (delta_xy / norm)
    return out


def _yaw_from_quat_wxyz(quat_wxyz: torch.Tensor) -> torch.Tensor:
    """Yaw (rotation about world z) from a (w, x, y, z) quaternion."""
    w, x, y, z = quat_wxyz[:, 0], quat_wxyz[:, 1], quat_wxyz[:, 2], quat_wxyz[:, 3]
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return torch.atan2(siny_cosp, cosy_cosp)


def _square_offsets(env) -> dict[str, torch.Tensor]:
    """xy offset (num_envs, 2) of each utensil from the centre of its evaluation square."""
    plate_xy = env.scene[_PLATE_NAME].data.root_pos_w[:, :2]
    offsets = {}
    for name, side in _SQUARE_SIDE.items():
        offset = env.scene[name].data.root_pos_w[:, :2] - plate_xy
        offset = offset.clone()
        offset[:, 0] -= side * _SQUARE_CENTER_X
        offsets[name] = offset
    return offsets


def _in_evaluation_squares(env) -> torch.Tensor:
    """(num_envs,) bool: the success rule of ``eval/cutlery_arrangement_eval.py``."""
    inside = [torch.all(torch.abs(offset) <= _SQUARE_HALF_SIZE, dim=1) for offset in _square_offsets(env).values()]
    return torch.stack(inside).all(dim=0)


def _find_body_index(robot, body_name: str) -> int:
    if hasattr(robot, "find_bodies"):
        body_ids, _ = robot.find_bodies(body_name)
        if len(body_ids) > 0:
            return int(body_ids[0])

    body_names = getattr(robot.data, "body_names", None)
    if body_names is not None and body_name in body_names:
        return body_names.index(body_name)

    return -1


# ---------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------


class CutleryArrangementStateMachine(StateMachineBase):
    """Scripted Franka policy for arranging cutlery around a plate.

    Picks up the fork and places it on the +y (left) side of the plate,
    then picks up the knife and places it on the -y (right) side.

    Each object goes through 7 phases:

    0. Move above object
    1. Approach down to object
    2. Close gripper to grasp
    3. Lift object upward
    4. Move above target position (beside plate)
    5. Lower and release
    6. Retreat upward

    The action vector is ``[panda_joint1, ..., panda_joint7, gripper]``.
    """

    MAX_STEPS: int = len(_PICK_ORDER) * sum(_PHASE_DURATIONS_PER_OBJECT) + 100
    PICK_ORDER: tuple[str, ...] = _PICK_ORDER
    PLACE_X_SIGNS: tuple[float, ...] = _PLACE_X_SIGNS
    GRASP_RETREAT: dict[str, float] = _GRASP_RETREAT_PER_OBJECT

    def __init__(self) -> None:
        self._start_pos: dict[str, torch.Tensor] = {}
        self._max_z: dict[str, torch.Tensor] = {}
        self._max_reach: dict[str, torch.Tensor] = {}
        self._place_error: dict[str, torch.Tensor] = {}
        self._grasp_anchor_w: torch.Tensor | None = None
        self._step_count: int = 0
        self._episode_done: bool = False
        self._ee_body_idx: int = -1
        self._jacobi_body_idx: int = -1
        self._arm_joint_ids: list[int] = []
        self._jacobi_joint_ids: list[int] = []
        self._rest_joint_pos: torch.Tensor | None = None
        self._rest_ee_pos_w: torch.Tensor | None = None
        self._initial_ee_pos_w: torch.Tensor | None = None
        self._gripper_down_yaw_w: torch.Tensor | None = None
        self._gripper_down_yaw_offset_w: torch.Tensor | None = None
        self._current_object_idx: int = 0
        self._event: int = 0
        self._events_dt: list[int] = list(_PHASE_DURATIONS_PER_OBJECT) * len(_PICK_ORDER)

    # ------------------------------------------------------------------
    # StateMachineBase interface
    # ------------------------------------------------------------------

    def setup(self, env) -> None:
        robot = env.scene["robot"]
        self._ee_body_idx = _find_body_index(robot, _EE_BODY_NAME)
        joint_names = list(robot.data.joint_names)
        missing = [j for j in _FRANKA_ARM_JOINT_NAMES if j not in joint_names]
        if missing:
            raise ValueError(f"Missing Franka joints {missing} in {joint_names}")
        self._arm_joint_ids = [joint_names.index(j) for j in _FRANKA_ARM_JOINT_NAMES]

        if self._ee_body_idx < 0:
            raise ValueError(f"Could not find body '{_EE_BODY_NAME}' in Franka.")
        if robot.is_fixed_base:
            self._jacobi_body_idx = self._ee_body_idx - 1
            self._jacobi_joint_ids = self._arm_joint_ids
        else:
            self._jacobi_body_idx = self._ee_body_idx
            self._jacobi_joint_ids = [jid + 6 for jid in self._arm_joint_ids]

        self._rest_joint_pos = torch.zeros(env.num_envs, len(joint_names), device=env.device)
        for idx, name in enumerate(joint_names):
            if name in _FRANKA_REST_JOINT_POS:
                self._rest_joint_pos[:, idx] = _FRANKA_REST_JOINT_POS[name]

        robot.write_joint_state_to_sim(
            position=self._rest_joint_pos,
            velocity=torch.zeros_like(self._rest_joint_pos),
        )
        env.sim.step(render=False)
        env.scene.update(dt=env.physics_dt)
        self._rest_ee_pos_w = self._ee_pos_w(robot).clone()

    def success_mask(self, env) -> torch.Tensor:
        """(num_envs,) bool: which envs completed the task."""
        plate_pos = env.scene[_PLATE_NAME].data.root_pos_w - env.scene.env_origins
        fork_pos = env.scene[_FORK_NAME].data.root_pos_w - env.scene.env_origins
        knife_pos = env.scene[_KNIFE_NAME].data.root_pos_w - env.scene.env_origins

        done = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

        fork_dist_xy = torch.norm(fork_pos[:, :2] - plate_pos[:, :2], dim=1)
        knife_dist_xy = torch.norm(knife_pos[:, :2] - plate_pos[:, :2], dim=1)

        done = torch.logical_and(done, fork_dist_xy <= _SUCCESS_MAX_DIST_XY)
        done = torch.logical_and(done, knife_dist_xy <= _SUCCESS_MAX_DIST_XY)
        done = torch.logical_and(done, fork_pos[:, 0] < plate_pos[:, 0]) # fork left
        done = torch.logical_and(done, knife_pos[:, 0] > plate_pos[:, 0]) # knife right

        return done

    def check_success(self, env) -> bool:
        """True when every env completed the task."""
        return bool(self.success_mask(env).all().item())

    def pre_step(self, env) -> None:
        pass

    def get_action(self, env) -> torch.Tensor:
        robot = env.scene["robot"]

        device = env.device
        num_envs = env.num_envs

        self._track_objects(env)
        obj_name = self.PICK_ORDER[self._current_object_idx]
        x_sign = self.PLACE_X_SIGNS[self._current_object_idx]
        obj_pos_w = env.scene[obj_name].data.root_pos_w.clone()
        obj_quat_w = env.scene[obj_name].data.root_quat_w.clone()
        plate_pos_w = env.scene[_PLATE_NAME].data.root_pos_w.clone()
        robot_root_pos_w = robot.data.root_pos_w.clone()

        place_target_w = self._place_target_w(robot, obj_pos_w, plate_pos_w, x_sign)

        if self._step_count == 0 and self._event == 0:
            self._initial_ee_pos_w = self._ee_pos_w(robot).clone()

        phase_in_cycle = self._event % _PHASES_PER_OBJECT

        target_quat_w = self._gripper_down_quat_w(
            obj_quat_w,
            obj_name,
            num_envs,
            device,
            obj_quat_w.dtype,
            yaw_offset=_GRASP_YAW_OFFSET,
        )

        grasp_anchor_w = _retreat_xy_toward(
            obj_pos_w,
            robot_root_pos_w,
            self.GRASP_RETREAT.get(obj_name, 0.0),
        )
        self._grasp_anchor_w = grasp_anchor_w

        if phase_in_cycle == 0:
            target_pos_w, gripper_cmd = self._phase_move_above_object(obj_pos_w, num_envs, device)
        elif phase_in_cycle == 1:
            target_pos_w, gripper_cmd = self._phase_approach_object(grasp_anchor_w, num_envs, device)
        elif phase_in_cycle == 2:
            target_pos_w, gripper_cmd = self._phase_grasp(grasp_anchor_w, num_envs, device)
        elif phase_in_cycle == 3:
            target_pos_w, gripper_cmd = self._phase_lift(obj_pos_w, num_envs, device)
        elif phase_in_cycle == 4:
            target_pos_w, gripper_cmd = self._phase_move_above_place(place_target_w, num_envs, device)
        elif phase_in_cycle == 5:
            target_pos_w, gripper_cmd = self._phase_lower_to_release(place_target_w, num_envs, device)
        else:
            target_pos_w, gripper_cmd = self._phase_retreat(place_target_w, num_envs, device)

        self._track_hand(robot, obj_name, phase_in_cycle, target_pos_w)
        return self._joint_position_franka_action(env, target_pos_w, target_quat_w, gripper_cmd)

    def _place_target_w(self, robot, obj_pos_w, plate_pos_w, x_sign: float) -> torch.Tensor:
        """Where the hand releases the current utensil (z is the plate's)."""
        target = plate_pos_w.clone()
        target[:, 0] += x_sign * _PLACE_OFFSET
        return target

    # ------------------------------------------------------------------
    # Per-attempt report (does not influence the actions)
    # ------------------------------------------------------------------

    def _track_objects(self, env) -> None:
        for name in _SQUARE_SIDE:
            pos = env.scene[name].data.root_pos_w
            if name not in self._start_pos:
                self._start_pos[name] = (pos - env.scene.env_origins).clone()
                self._max_z[name] = pos[:, 2].clone()
            self._max_z[name] = torch.maximum(self._max_z[name], pos[:, 2])

    def _track_hand(self, robot, obj_name: str, phase: int, target_pos_w: torch.Tensor) -> None:
        """Furthest horizontal stretch while handling a utensil, and how far the hand is from the drop point."""
        hand = self._ee_pos_w(robot)
        reach = torch.linalg.norm(hand[:, :2] - robot.data.root_pos_w[:, :2], dim=1)
        previous = self._max_reach.get(obj_name)
        self._max_reach[obj_name] = reach.clone() if previous is None else torch.maximum(previous, reach)
        if phase == 5:
            self._place_error[obj_name] = torch.linalg.norm(hand[:, :2] - target_pos_w[:, :2], dim=1)

    def episode_report(self, env) -> list[str]:
        """One JSON line per env: where each utensil started, how high it was lifted and where it ended.

        ``reach_cm`` is the hand's largest horizontal distance from the robot base while handling the
        utensil; ``hand_err_cm`` is the hand's distance from the drop point when it opens.
        """
        offsets = _square_offsets(env)
        saved = self.success_mask(env).tolist()
        official = _in_evaluation_squares(env).tolist()
        lines = []
        for i in range(env.num_envs):
            row = {"env": i, "saved": saved[i], "official": official[i]}
            for name in _SQUARE_SIDE:
                if name not in self._start_pos:
                    continue
                start = self._start_pos[name][i]
                row[name] = {
                    "start": [round(v, 4) for v in start[:2].tolist()],
                    "lift_cm": round(100 * (self._max_z[name][i] - start[2] - env.scene.env_origins[i, 2]).item(), 1),
                    "off_cm": [round(100 * v, 1) for v in offsets[name][i].tolist()],
                }
                if name in self._max_reach:
                    row[name]["reach_cm"] = round(100 * self._max_reach[name][i].item(), 1)
                if name in self._place_error:
                    row[name]["hand_err_cm"] = round(100 * self._place_error[name][i].item(), 1)
            lines.append(json.dumps(row))
        return lines

    # ------------------------------------------------------------------
    # Phase helpers
    # ------------------------------------------------------------------

    def _phase_move_above_object(self, obj_pos_w, num_envs, device):
        target = obj_pos_w.clone()
        target[:, 2] += _HOVER_Z_OFFSET
        if self._initial_ee_pos_w is not None:
            denom = max(self._events_dt[self._event] - 1, 1)
            alpha = min(self._step_count / denom, 1.0)
            target = (1.0 - alpha) * self._initial_ee_pos_w + alpha * target
        return target, _constant_gripper(num_envs, device, _GRIPPER_OPEN)

    def _phase_approach_object(self, obj_pos_w, num_envs, device):
        target = obj_pos_w.clone()
        target[:, 2] += _GRASP_Z_OFFSET
        return target, _constant_gripper(num_envs, device, _GRIPPER_OPEN)

    def _phase_grasp(self, obj_pos_w, num_envs, device):
        # Hold the same height as the approach phase so the EE doesn't keep
        # descending while the fingers are closing — that timing race causes
        # empty grasps.
        target = obj_pos_w.clone()
        target[:, 2] += _GRASP_Z_OFFSET
        return target, _constant_gripper(num_envs, device, _GRIPPER_CLOSE)

    def _phase_lift(self, obj_pos_w, num_envs, device):
        target = obj_pos_w.clone()
        target[:, 2] += _LIFT_Z_OFFSET
        return target, _constant_gripper(num_envs, device, _GRIPPER_CLOSE)

    def _phase_move_above_place(self, place_pos_w, num_envs, device):
        target = place_pos_w.clone()
        target[:, 2] += _LIFT_Z_OFFSET
        return target, _constant_gripper(num_envs, device, _GRIPPER_CLOSE)

    def _phase_lower_to_release(self, place_pos_w, num_envs, device):
        target = place_pos_w.clone()
        target[:, 2] += _RELEASE_Z_OFFSET
        return target, _constant_gripper(num_envs, device, _GRIPPER_CLOSE)

    def _phase_retreat(self, place_pos_w, num_envs, device):
        target = place_pos_w.clone()
        target[:, 2] += _LIFT_Z_OFFSET
        return target, _constant_gripper(num_envs, device, _GRIPPER_OPEN)

    # ------------------------------------------------------------------
    # Timeline
    # ------------------------------------------------------------------

    def advance(self) -> None:
        if self._episode_done:
            return

        self._step_count += 1
        if self._step_count < self._events_dt[self._event]:
            return

        self._event += 1
        self._step_count = 0

        if self._event >= len(self._events_dt):
            self._episode_done = True
            return

        new_obj_idx = self._event // _PHASES_PER_OBJECT
        if new_obj_idx != self._current_object_idx:
            self._current_object_idx = new_obj_idx
            self._initial_ee_pos_w = None
            self._gripper_down_yaw_w = None
            self._gripper_down_yaw_offset_w = None

    def reset(self) -> None:
        self._step_count = 0
        self._episode_done = False
        self._event = 0
        self._current_object_idx = 0
        self._initial_ee_pos_w = None
        self._gripper_down_yaw_w = None
        self._gripper_down_yaw_offset_w = None
        self._start_pos = {}
        self._max_z = {}
        self._max_reach = {}
        self._place_error = {}

    # ------------------------------------------------------------------
    # IK / control helpers (same as CupStackingStateMachine)
    # ------------------------------------------------------------------

    def _ee_pos_w(self, robot) -> torch.Tensor:
        body_idx = self._ee_body_idx if self._ee_body_idx >= 0 else -1
        return robot.data.body_pos_w[:, body_idx, :]

    def _ee_quat_w(self, robot) -> torch.Tensor:
        body_idx = self._ee_body_idx if self._ee_body_idx >= 0 else -1
        return robot.data.body_quat_w[:, body_idx, :]

    def _joint_position_franka_action(
        self,
        env,
        target_pos_w: torch.Tensor,
        target_quat_w: torch.Tensor,
        gripper_cmd: torch.Tensor,
    ) -> torch.Tensor:
        robot = env.scene["robot"]
        root_pos_w = robot.data.root_pos_w
        root_quat_w = robot.data.root_quat_w
        root_quat_inv = quat_inv(root_quat_w)

        target_pos_root = quat_apply(root_quat_inv, target_pos_w - root_pos_w)
        ee_pos_root = quat_apply(root_quat_inv, self._ee_pos_w(robot) - root_pos_w)
        delta_pos_root = _clamp_delta(target_pos_root - ee_pos_root)

        delta_quat_w = _shortest_quat(quat_mul(target_quat_w, quat_inv(self._ee_quat_w(robot))))
        delta_rot_w = axis_angle_from_quat(delta_quat_w)
        delta_rot_root = _clamp_delta(quat_apply(root_quat_inv, delta_rot_w), _MAX_ROT_DELTA)

        pose_delta_root = torch.cat([delta_pos_root, delta_rot_root], dim=-1)
        joint_pos_target = self._arm_joint_pos(robot) + self._compute_delta_joint_pos(
            pose_delta_root, self._ee_jacobian_root(robot)
        )
        joint_pos_target = self._clamp_arm_joint_pos(robot, joint_pos_target)
        return torch.cat([joint_pos_target, gripper_cmd], dim=-1)

    def _arm_joint_pos(self, robot) -> torch.Tensor:
        if not self._arm_joint_ids:
            raise RuntimeError("setup() must run before requesting actions.")
        return robot.data.joint_pos[:, self._arm_joint_ids]

    def _ee_jacobian_root(self, robot) -> torch.Tensor:
        if self._jacobi_body_idx < 0 or not self._jacobi_joint_ids:
            raise RuntimeError("setup() must run before requesting actions.")

        jacobian = robot.root_physx_view.get_jacobians()[
            :, self._jacobi_body_idx, :, self._jacobi_joint_ids
        ].clone()
        root_rot_matrix = matrix_from_quat(quat_inv(robot.data.root_quat_w))
        jacobian[:, :3, :] = torch.bmm(root_rot_matrix, jacobian[:, :3, :])
        jacobian[:, 3:, :] = torch.bmm(root_rot_matrix, jacobian[:, 3:, :])
        return jacobian

    def _compute_delta_joint_pos(self, pose_delta: torch.Tensor, jacobian: torch.Tensor) -> torch.Tensor:
        jacobian_t = torch.transpose(jacobian, dim0=1, dim1=2)
        lambda_matrix = (_IK_DLS_LAMBDA**2) * torch.eye(
            jacobian.shape[1], device=jacobian.device, dtype=jacobian.dtype
        )
        delta_joint_pos = (
            jacobian_t @ torch.inverse(jacobian @ jacobian_t + lambda_matrix) @ pose_delta.unsqueeze(-1)
        )
        return delta_joint_pos.squeeze(-1)

    def _clamp_arm_joint_pos(self, robot, joint_pos: torch.Tensor) -> torch.Tensor:
        joint_pos_limits = getattr(robot.data, "soft_joint_pos_limits", None)
        if joint_pos_limits is None:
            joint_pos_limits = getattr(robot.data, "joint_pos_limits", None)
        if joint_pos_limits is None:
            return joint_pos
        arm_joint_pos_limits = joint_pos_limits[:, self._arm_joint_ids, :]
        return torch.clamp(joint_pos, arm_joint_pos_limits[..., 0], arm_joint_pos_limits[..., 1])

    def _gripper_down_quat_w(
        self,
        obj_quat_w: torch.Tensor,
        obj_name: str,
        num_envs: int,
        device: torch.device,
        dtype: torch.dtype,
        yaw_offset: float = 0.0,
    ) -> torch.Tensor:
        if self._gripper_down_yaw_w is None or self._gripper_down_yaw_w.shape[0] != num_envs:
            base_yaw = _yaw_from_quat_wxyz(obj_quat_w).to(device=device, dtype=dtype) # gripper aligned with the orientation of the object
            self._gripper_down_yaw_offset_w = torch.empty(num_envs, device=device, dtype=dtype).uniform_(
                _GRIPPER_DOWN_YAW_OFFSET_RANGE[0],
                _GRIPPER_DOWN_YAW_OFFSET_RANGE[1],
            )
            if obj_name == _KNIFE_NAME:
                base_yaw = torch.zeros_like(base_yaw) # fixed direction
            self._gripper_down_yaw_w = (
                base_yaw + yaw_offset + self._gripper_down_yaw_offset_w
            ).clone()

        roll = torch.full((num_envs,), _GRIPPER_DOWN_ROLL_W, device=device, dtype=dtype)
        pitch = torch.full((num_envs,), _GRIPPER_DOWN_PITCH_W, device=device, dtype=dtype)
        yaw = self._gripper_down_yaw_w.to(device=device, dtype=dtype)
        return quat_from_euler_xyz(roll, pitch, yaw)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_episode_done(self) -> bool:
        return self._episode_done

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def task_object_names(self) -> tuple[str, ...]:
        return (_FORK_NAME, _KNIFE_NAME, _PLATE_NAME)


class CenteredCutleryArrangementStateMachine(CutleryArrangementStateMachine):
    """Fork first, both utensils centred in their evaluation squares, judged by the evaluation rule.

    Differences from :class:`CutleryArrangementStateMachine`:

    * The fork is moved before the knife. With the knife first, the knife is laid down where the
      fork can still be lying in the evaluation's start area.
    * The *utensil*, not the hand, is aimed at the centre of its square: the hand grasps a few
      centimetres short of the utensil's origin, so the offset held at the end of the lift is subtracted.
    * The hand hovers over the grasp point and lifts straight up from it. The default script aims at
      the utensil's origin, which moves along with the hand, so the hand drifts outwards while it lifts;
      a knife that starts far away takes the arm to full stretch.
    * The knife is held by its handle, 8 cm nearer to the robot than its origin.
    * An attempt counts as successful only if it passes the evaluation file's rule.
    """

    PICK_ORDER = (_FORK_NAME, _KNIFE_NAME)
    PLACE_X_SIGNS = (_SQUARE_SIDE[_FORK_NAME], _SQUARE_SIDE[_KNIFE_NAME])
    GRASP_RETREAT = {_FORK_NAME: 0.025, _KNIFE_NAME: 0.08}

    def __init__(self) -> None:
        super().__init__()
        self._held_offset_xy: torch.Tensor | None = None
        self._lift_from_w: torch.Tensor | None = None

    def _phase_move_above_object(self, obj_pos_w, num_envs, device):
        return super()._phase_move_above_object(self._grasp_anchor_w, num_envs, device)

    def _phase_grasp(self, obj_pos_w, num_envs, device):
        if self._step_count == 0:
            self._lift_from_w = obj_pos_w.clone()  # the grasp point, before the fingers touch the utensil
        return super()._phase_grasp(obj_pos_w, num_envs, device)

    def _phase_lift(self, obj_pos_w, num_envs, device):
        return super()._phase_lift(self._lift_from_w, num_envs, device)

    def success_mask(self, env) -> torch.Tensor:
        return _in_evaluation_squares(env)

    def _place_target_w(self, robot, obj_pos_w, plate_pos_w, x_sign: float) -> torch.Tensor:
        target = plate_pos_w.clone()
        target[:, 0] += x_sign * _SQUARE_CENTER_X
        phase = self._event % _PHASES_PER_OBJECT
        if phase == 4 and self._step_count == 0:
            held = obj_pos_w[:, :2] - self._ee_pos_w(robot)[:, :2]
            missed = torch.linalg.norm(held, dim=1, keepdim=True) > _MAX_HELD_OFFSET
            self._held_offset_xy = torch.where(missed, torch.zeros_like(held), held)
        if phase >= 4 and self._held_offset_xy is not None:
            target[:, :2] -= self._held_offset_xy
        return target

    def reset(self) -> None:
        super().reset()
        self._held_offset_xy = None
        self._lift_from_w = None
