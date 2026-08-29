# Copyright (c) 2026 K1 soccer gait -> Isaac Lab 2.3.0 migration.
# K1EnvCfg - DirectRLEnvCfg for the K1 sprint/turn gait (Isaac Lab 2.3.0).
#
# All values are converted 1:1 from the legacy Isaac Gym `Parameter_Walk.yaml`
# (envs/K1/Parameter_Walk.yaml). Hyper-parameters used only by the legacy runner
# (basic/runner/algorithm sections) are NOT part of this cfg; they live in
# `scripts/agent_cfgs.py` (rsl-rl OnPolicyRunner) instead.
from __future__ import annotations

from dataclasses import field

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass

from .k1_asset_cfg import K1_ARTICULATION_CFG


@configclass
class EventCfg:
    """Startup domain randomization.

    Legacy parity note:
    The old `_process_rigid_shape_props()` randomized **foot-shape** friction /
    compliance / restitution per env. Friction and restitution are reproduced here
    via the native material-randomization term. *Compliance* is NOT portable to
    Isaac Lab 2.3: the PhysX tensor API does not expose `set_compliant_*`
    (isaac-sim/IsaacLab#4706), so the foot softness randomization is dropped.
    """

    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["left_foot_link", "right_foot_link"]),
            "static_friction_range": (0.1, 2.0),
            "dynamic_friction_range": (0.1, 2.0),
            "restitution_range": (0.1, 0.9),
            "num_buckets": 64,
        },
    )


@configclass
class CommandsCfg:
    """Command sampling ranges (from yaml `commands` section)."""

    num_commands: int = 10  # x, y, yaw, freq, yawL, yawR, pitch, roll, offset_x, offset_y
    resampling_time_s: tuple[float, float] = (2.0, 5.0)
    still_proportion: float = 0.0
    lin_vel_x: tuple[float, float] = (-1.6, 2.0)
    lin_vel_y: tuple[float, float] = (-1.2, 1.2)
    ang_vel_yaw: tuple[float, float] = (-2.5, 2.5)
    gait_frequency: tuple[float, float] = (1.6, 3.2)
    foot_yaw_L: tuple[float, float] = (-0.7, 0.7)
    foot_yaw_R: tuple[float, float] = (-0.7, 0.7)
    body_pitch_target: tuple[float, float] = (-0.1, 0.3)
    body_roll_target: tuple[float, float] = (-0.1, 0.1)
    feet_offset_x_target: tuple[float, float] = (-0.15, 0.15)
    feet_offset_y_target: tuple[float, float] = (-0.08, 0.15)

    # curriculum (disabled in the K1 yaml, kept for parity)
    curriculum: bool = False
    update_rate: float = 0.1
    lin_vel_levels: int = 10
    ang_vel_levels: int = 10
    lin_vel_x_resolution: float = 0.2
    lin_vel_y_resolution: float = 0.1
    ang_vel_resolution: float = 0.2
    episode_length_toler: float = 0.1
    lin_vel_x_toler: float = 0.4
    lin_vel_y_toler: float = 0.2
    ang_vel_yaw_toler: float = 0.2


@configclass
class RewardsCfg:
    """Reward scales and reward-specific hyper-parameters (from yaml `rewards`)."""

    # scales - kept verbatim (zero-valued ones are filtered at runtime)
    scales: dict[str, float] = field(default_factory=lambda: {
        "survival": 0.25,
        "tracking_lin_vel_x": 1.0,
        "tracking_lin_vel_y": 1.0,
        "tracking_ang_vel": 1.5,
        "speed_bonus": 0.5,
        "base_height": -20.0,
        "foot_yaw_L": -1.0,
        "foot_yaw_R": -1.0,
        "orientation": -20.0,
        "torques": -3.0e-4,
        "torque_tiredness": -1.0e-2,
        "power": -3.0e-3,
        "lin_vel_z": -2.0,
        "ang_vel_xy": -0.2,
        "dof_vel": -2.0e-4,
        "dof_acc": -2.0e-7,
        "root_acc": -1.0e-4,
        "action_rate": -1.5,
        "dof_pos_limits": -1.0,
        "dof_vel_limits": -0.0,
        "torque_limits": -0.0,
        "collision": -1.0,
        "feet_slip": -0.1,
        "feet_vel_z": -0.0,
        "feet_yaw_diff": -0.5,
        "feet_yaw_mean": -0.5,
        "feet_roll": -0.2,
        "feet_pitch": -0.1,
        "feet_offset_x": -2.0,
        "feet_offset_y": -2.0,
        "feet_swing": 6.0,
    })

    # params
    episode_length_s: float = 30.0
    terminate_height: float = 0.35
    terminate_vel: float = 50.0
    terminate_contacts_on: list[str] = field(default_factory=list)
    penalize_contacts_on: list[str] = field(default_factory=lambda: [
        "Trunk", "H1", "H2", "AL", "AR", "Waist", "Hip", "Shank", "Ankle",
    ])
    only_positive_rewards: bool = True
    tracking_sigma: float = 0.30
    speed_bonus_threshold: float = 1.0
    base_height_target: float = 0.52
    soft_dof_pos_limit: float = 1.0
    soft_dof_vel_limit: float = 1.0
    soft_torque_limit: float = 1.0
    swing_period: float = 0.2
    feet_distance_ref: float = 0.18


@configclass
class NormalizationCfg:
    """Observation/state normalization + control scaling (from yaml `normalization`)."""

    gravity: float = 1.0
    lin_vel: float = 1.0
    ang_vel: float = 1.0
    gait_frequency: float = 1.0
    foot_yaw: float = 1.0
    body_pitch_target: float = 1.0
    body_roll_target: float = 1.0
    feet_offset_x_target: float = 1.0
    feet_offset_y_target: float = 1.0
    dof_pos: float = 1.0
    dof_vel: float = 0.1
    filter_weight: float = 0.1
    push_force: float = 0.1
    push_torque: float = 0.5
    clip_actions: float = 1.0


@configclass
class NoiseCfg:
    """Observation noise (gaussian, additive) ranges from yaml `noise`."""

    gravity: tuple[float, float] = (0.0, 0.01)
    lin_vel: tuple[float, float] = (0.0, 0.05)
    ang_vel: tuple[float, float] = (0.0, 0.1)
    dof_pos: tuple[float, float] = (0.0, 0.01)
    dof_vel: tuple[float, float] = (0.0, 0.1)
    height: tuple[float, float] = (0.0, 0.02)


@configclass
class RandomizationCfg:
    """Domain-randomization ranges from yaml `randomization`."""

    # reset-time randomization
    init_dof_pos: tuple[float, float] = (0.0, 0.05)          # gaussian additive
    init_base_pos_xy: tuple[float, float] = (-1.0, 1.0)      # uniform additive
    init_base_lin_vel_xy: tuple[float, float] = (0.0, 0.1)   # gaussian additive

    # base mass / COM randomization (recorded into privileged obs)
    base_mass: tuple[float, float] = (0.8, 1.2)              # uniform scaling
    base_com: tuple[float, float] = (-0.1, 0.1)              # uniform additive
    other_mass: tuple[float, float] = (0.98, 1.02)           # uniform scaling
    other_com: tuple[float, float] = (-0.005, 0.005)         # uniform additive

    # kicks (impulse-like velocity perturbation)
    kick_interval_s: float = 4.0
    kick_lin_vel: tuple[float, float] = (0.0, 0.15)          # gaussian additive
    kick_ang_vel: tuple[float, float] = (0.0, 0.04)          # gaussian additive

    # pushes (body force/torque applied on the base link, local space)
    push_interval_s: float = 5.0
    push_duration_s: float = 1.0
    push_force: tuple[float, float] = (0.0, 15.0)            # gaussian additive
    push_torque: tuple[float, float] = (0.0, 2.0)            # gaussian additive

    # joint PD / friction randomization (written into the implicit actuators)
    dof_stiffness: tuple[float, float] = (0.95, 1.05)        # uniform scaling
    dof_damping: tuple[float, float] = (0.95, 1.05)          # uniform scaling
    dof_friction: tuple[float, float] = (0.0, 2.0)           # uniform additive

    # foot collision material randomization
    friction: tuple[float, float] = (0.1, 2.0)
    compliance: tuple[float, float] = (0.5, 1.5)
    restitution: tuple[float, float] = (0.1, 0.9)


@configclass
class AssetCfg:
    """Robot asset metadata (from yaml `asset` / `init_state` / `control`)."""

    base_name: str = "Trunk"
    foot_names: list[str] = field(default_factory=lambda: ["left_foot_link", "right_foot_link"])
    feet_edge_pos: list[list[float]] = field(default_factory=lambda: [
        [0.1215, 0.05, -0.03],
        [0.1215, -0.05, -0.03],
        [-0.1015, 0.05, -0.03],
        [-0.1015, -0.05, -0.03],
    ])
    init_state_pos: tuple[float, float, float] = (0.0, 0.0, 0.58)


@configclass
class K1EnvCfg(DirectRLEnvCfg):
    """Isaac Lab 2.3.0 DirectRLEnv config for the K1 ParameterWalk (soccer sprint gait)."""

    # --- gym spaces (legacy yaml `env` section) ---
    action_space: int = 12
    observation_space: int = 54
    state_space: int = 14

    # --- simulation / stepping (from yaml `sim` + `control`) ---
    decimation: int = 10
    episode_length_s: float = 30.0
    seed: int = 42
    is_finite_horizon: bool = False

    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(
        dt=0.002,
        render_interval=10,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        physx=sim_utils.PhysxCfg(
            solver_type=1,  # 1: TGS
            max_position_iteration_count=4,
            max_velocity_iteration_count=1,
            bounce_threshold_velocity=0.2,
        ),
    )

    # --- scene (plain InteractiveSceneCfg; the terrain is an env-cfg field that
    # _setup_scene() instantiates manually - the canonical DirectRLEnv pattern) ---
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=4096,
        env_spacing=1.0,
        replicate_physics=True,
        clone_in_fabric=True,
    )

    # --- terrain (top-level field; K1 yaml terrain.type == "plane") ---
    terrain: TerrainImporterCfg = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        physics_material=sim_utils.RigidBodyMaterialCfg(
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
    )

    # --- robot articulation (DirectRLEnv pattern: asset lives on the env cfg) ---
    robot: ArticulationCfg = K1_ARTICULATION_CFG

    # --- migrated nested cfg groups ---
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    normalization: NormalizationCfg = NormalizationCfg()
    noise: NoiseCfg = NoiseCfg()
    randomization: RandomizationCfg = RandomizationCfg()
    asset: AssetCfg = AssetCfg()

    # --- startup domain randomization (foot friction / restitution) ---
    events: EventCfg = EventCfg()

    # --- control ---
    action_scale: float = 1.0

    # --- debug / logging ---
    log_csv: bool = False  # per-step CSV dump of actions/observations (debug only, slows training)
    debug_feet_offset: bool = False  # print feet_x_offset in play mode
