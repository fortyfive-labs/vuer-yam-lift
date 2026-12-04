"""MuJoCo YAM arm task with a fixed-rate vuer-env interface."""

import json
from dataclasses import dataclass
from math import ceil, cos, exp, isclose, sin
from pathlib import Path

import mujoco
import numpy as np

from vuer_env import Env, EnvSpec
from vuer_env.spaces import Box, Dict


@dataclass(frozen=True)
class Simulation:
    physics_dt: float
    decimation: int
    episode_seconds: float
    solver_iterations: int
    line_search_iterations: int
    impedance_ratio: float
    integrator: str
    solver: str
    cone: str
    arm_base_height: float
    arm_joints: list[str]
    home_position: list[float]
    motor_position_gains: list[float]
    motor_velocity_gains: list[float]
    motor_force_limits: list[float]
    motor_armatures: list[float]
    action_force_fraction: float
    cube_position_bounds: list[list[float]]
    goal_position_bounds: list[list[float]]
    goal_refresh_seconds: list[float]
    soft_joint_fraction: float
    floor_contact_limit: float
    pad_friction_bounds: list[list[float]]
    success_distance: float

    @classmethod
    def read(cls, path: str | Path) -> "Simulation":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

    @property
    def control_dt(self) -> float:
        return self.physics_dt * self.decimation

    def compile(self, model_path: str | Path) -> mujoco.MjModel:
        spec = mujoco.MjSpec.from_file(str(model_path))
        opt = spec.option
        opt.timestep = self.physics_dt
        opt.integrator = getattr(mujoco.mjtIntegrator, "mjINT_" + self.integrator.upper())
        opt.solver = getattr(mujoco.mjtSolver, "mjSOL_" + self.solver.upper())
        opt.cone = getattr(mujoco.mjtCone, "mjCONE_" + self.cone.upper())
        opt.iterations = self.solver_iterations
        opt.ls_iterations = self.line_search_iterations
        opt.impratio = self.impedance_ratio
        spec.body("arm").pos[2] = self.arm_base_height
        for joint, gain, damping, force, armature in zip(
            self.arm_joints[:-1],
            self.motor_position_gains,
            self.motor_velocity_gains,
            self.motor_force_limits,
            self.motor_armatures,
            strict=True,
        ):
            motor = spec.add_actuator(
                name=joint,
                target=joint,
                trntype=mujoco.mjtTrn.mjTRN_JOINT,
                forcelimited=mujoco.mjtLimited.mjLIMITED_TRUE,
                forcerange=(-force, force),
            )
            motor.set_to_position(kp=gain, kv=damping)
            spec.joint(joint).armature = armature
        for geom in spec.geoms:
            if not geom.name.endswith("_collision"):
                continue
            hand = geom.name.startswith(("link6", "lf_", "rf_"))
            geom.contype = geom.conaffinity = int(hand)
            geom.condim = 3
            geom.friction = (0.6, 0.005, 0.0001)
            if geom.name.startswith(("lf_down", "rf_down")) and geom.name[7:-10] in {
                "6", "7", "8", "9", "10", "11",
            }:
                geom.condim = 6
                geom.priority = 1
                geom.friction = (1.0, 0.005, 0.0005)
                geom.solref = (0.01, 1.0)
        return spec.compile()


class YamCubeLift(Env):
    """Lift the cube to a sampled goal with relative joint-position controls."""

    def __init__(
        self, model_path, config_path, *, observation_noise=True, separate_critic=False
    ):
        self.cfg = Simulation.read(config_path)
        self.model = self.cfg.compile(model_path)
        self.data = mujoco.MjData(self.model)
        self.rng = np.random.default_rng()
        self._noise = observation_noise
        self._separate_critic = separate_critic
        self._info = EnvSpec(
            backend="sim", connection="direct", robot="i2rt/yam",
            rate_hz=1 / self.cfg.control_dt,
        )
        action_dims = self.model.nu
        self._action_space = Box(
            np.full(action_dims, -np.inf, dtype=np.float32),
            np.full(action_dims, np.inf, dtype=np.float32),
            dtype=np.float32,
        )
        vector_space = Box(
            np.full(29, -np.inf, dtype=np.float32),
            np.full(29, np.inf, dtype=np.float32),
            dtype=np.float32,
        )
        self._obs_space = (
            Dict({"actor": vector_space, "critic": vector_space})
            if separate_critic
            else vector_space
        )
        self._joint_ids = [self.model.joint(name).id for name in self.cfg.arm_joints]
        self._qpos_ids = self.model.jnt_qposadr[self._joint_ids]
        self._qvel_ids = self.model.jnt_dofadr[self._joint_ids]
        self._grasp_site = self.model.site("grasp_site").id
        self._cube_id = self.model.body("cube").id
        self._cube_pose_start = self.model.jnt_qposadr[self.model.joint("cube_free").id]
        self._cube_vel_start = self.model.jnt_dofadr[self.model.joint("cube_free").id]
        self._floor_id = self.model.geom("floor").id
        self._hand_bodies = self._descendants(self.model.body("link_6").id)
        self._pads = np.array([
            i for i in range(self.model.ngeom) if self.model.geom_priority[i] == 1
        ])
        self._home = np.asarray(self.cfg.home_position)
        self._scale = self.cfg.action_force_fraction * (
            np.asarray(self.cfg.motor_force_limits) / self.cfg.motor_position_gains
        )
        joint_ranges = self.model.jnt_range[self._joint_ids]
        midpoint = joint_ranges.mean(axis=1)
        radius = (joint_ranges[:, 1] - midpoint) * self.cfg.soft_joint_fraction
        self._joint_lower = midpoint - radius
        self._joint_upper = midpoint + radius
        self._horizon = ceil(self.cfg.episode_seconds / self.cfg.control_dt)
        self._last_action = np.zeros(self.model.nu)
        self._goal = np.zeros(3)
        self._contact_force = np.zeros(6)
        self._done = True
        self._global_steps = 0
        self._pads_initialized = False

    @property
    def spec(self):
        return self._info

    @property
    def action_space(self):
        return self._action_space

    @property
    def observation_space(self):
        return self._obs_space

    def _descendants(self, root):
        bodies = {root}
        for body in range(root + 1, self.model.nbody):
            if self.model.body_parentid[body] in bodies:
                bodies.add(body)
        return bodies

    def _place_cube(self, pos, quat):
        start = self._cube_pose_start
        self.data.qpos[start:start + 3] = pos
        self.data.qpos[start + 3:start + 7] = quat
        start = self._cube_vel_start
        self.data.qvel[start:start + 6] = 0.0

    def _new_target(self, options):
        self._goal_time = self.rng.uniform(*self.cfg.goal_refresh_seconds)
        self._goal = np.asarray(
            options["goal_pos"] if "goal_pos" in options
            else self.rng.uniform(*self.cfg.goal_position_bounds)
        )
        cube = (
            options["cube_pos"] if "cube_pos" in options
            else self.rng.uniform(*self.cfg.cube_position_bounds)
        )
        yaw = self.rng.uniform(-3.14, 3.14)
        quat = options.get("cube_quat", (cos(yaw / 2), 0, 0, sin(yaw / 2)))
        self._place_cube(cube, quat)

    def _vectors(self):
        cube = self.data.xpos[self._cube_id]
        return cube - self.data.site_xpos[self._grasp_site], self._goal - cube

    def _observe(self):
        reach, lift = self._vectors()
        critic = np.concatenate((
            self.data.qpos[self._qpos_ids] - self._home,
            self.data.qvel[self._qvel_ids],
            reach,
            lift,
            self._last_action,
        )).astype(np.float32)
        actor = critic.copy()
        if self._noise:
            actor[:22] += self.rng.uniform(-self._noise_span, self._noise_span)
        info = {
            "critic": critic.tolist(),
            "goal_distance": float(np.linalg.norm(lift)),
            "success": bool(np.linalg.norm(lift) < self.cfg.success_distance),
            "cube_height": float(self.data.xpos[self._cube_id, 2]),
        }
        if self._separate_critic:
            return {"actor": actor, "critic": critic}, info
        return actor, info

    _noise_span = np.repeat((0.01, 1.5, 0.01), (8, 8, 6))

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        options = dict(options or {})
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self._qpos_ids] = self._home
        self.data.ctrl[:] = self._home[:-1]
        self._last_action.fill(0.0)
        self._steps = 0
        self._done = False
        if "pad_friction" in options:
            self.model.geom_friction[self._pads] = options["pad_friction"]
        elif not self._pads_initialized:
            pad_seed, = np.random.SeedSequence(seed).spawn(1)
            pad_rng = np.random.default_rng(pad_seed)
            lower, upper = np.asarray(self.cfg.pad_friction_bounds).T
            friction = pad_rng.uniform(np.log(lower), np.log(upper), (len(self._pads), 3))
            self.model.geom_friction[self._pads] = np.exp(friction)
            self.model.geom_friction[self._pads, 0] = pad_rng.uniform(
                lower[0], upper[0], len(self._pads)
            )
        self._pads_initialized = True
        self._velocity_cost = 10 ** min(self._global_steps // 12000, 2) / 100
        self._new_target(options)
        mujoco.mj_forward(self.model, self.data)
        return self._observe()

    def _over_force_limit(self):
        for index in range(self.data.ncon):
            geom1, geom2 = self.data.contact[index].geom
            if geom2 == self._floor_id:
                geom1, geom2 = geom2, geom1
            if geom1 == self._floor_id and self.model.geom_bodyid[geom2] in self._hand_bodies:
                mujoco.mj_contactForce(self.model, self.data, index, self._contact_force)
                if np.linalg.norm(self._contact_force[:3]) > self.cfg.floor_contact_limit:
                    return True
        return False

    def _reward(self, action):
        reach, lift = self._vectors()
        approach = exp(-float(reach @ reach) / 0.2**2)
        goal_error = float(lift @ lift)
        position = self.data.qpos[self._qpos_ids]
        velocity = np.abs(self.data.qvel[self._qvel_ids])
        limit_error = np.maximum(position - self._joint_upper, self._joint_lower - position)
        speed = np.maximum(velocity - 0.5, 0)
        change = action - self._last_action
        reward = (
            approach * (1 + exp(-goal_error / 0.3**2)) + exp(-goal_error / 0.05**2)
            - 0.01 * (change @ change)
            - 10 * np.maximum(limit_error, 0).sum()
            - self._velocity_cost * (speed @ speed)
        )
        return float(self.cfg.control_dt * reward)

    def step(self, action, *, modes=None, dt=None):
        if self._done:
            raise RuntimeError("reset the YAM task before stepping")
        if modes or (dt is not None and not isclose(dt, self.cfg.control_dt)):
            raise ValueError("YAM cube lift expects one fixed joint-position control tick")
        action = np.asarray(action, dtype=np.float64)
        if action.shape != self.action_space.shape or not np.isfinite(action).all():
            raise ValueError(f"expected a finite action of shape {self.action_space.shape}")
        self.data.ctrl[:] = self._home[:-1] + self._scale * action
        terminated = False
        for _ in range(self.cfg.decimation):
            mujoco.mj_step(self.model, self.data)
            terminated = self._over_force_limit() or terminated
        self._steps += 1
        self._global_steps += 1
        reward = self._reward(action)
        self._last_action[:] = action
        self._goal_time -= self.cfg.control_dt
        truncated = self._steps >= self._horizon
        self._done = terminated or truncated
        if self._goal_time <= 0 and not self._done:
            self._new_target({})
        mujoco.mj_forward(self.model, self.data)
        obs, info = self._observe()
        return obs, reward, terminated, truncated, info

    def close(self):
        self._done = True
