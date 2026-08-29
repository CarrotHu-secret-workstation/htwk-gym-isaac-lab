# Copyright (c) 2026 K1 soccer gait -> Isaac Lab 2.3.0 migration.
# ParameterWalkEnv - DirectRLEnv implementation of the K1 sprint/turn gait task.
#
# Ported 1:1 from the legacy Isaac Gym `envs/K1/parameter_walk.py` (backed up in
# `legacy_isaacgym/`). The observation / reward / randomization formulas are
# preserved; only the underlying APIs are replaced with Isaac Lab 2.3.0.
#
# Legacy task mapping:
#   step()          -> DirectRLEnv.step()           (base class)
#   _compute_torques-> _apply_action() + ImplicitActuator (PD gains in cfg)
#   _compute_observations -> _get_observations()    (returns {"policy", "critic"})
#   _compute_reward -> _get_rewards()
#   _check_termination  -> _get_dones() (terminated / truncated split)
#   reset / _reset_idx -> _reset_idx(env_ids)       (auto-called by the base)
from __future__ import annotations

import csv
import os
import time

import numpy as np
import torch

from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.utils.math import (
    euler_xyz_from_quat,
    quat_from_euler_xyz,
    quat_rotate,
    quat_rotate_inverse,
)

from .parameter_walk_env_cfg import K1EnvCfg


class ParameterWalkEnv(DirectRLEnv):
    """K1 ParameterWalk (soccer sprint gait) as an Isaac Lab 2.3.0 DirectRLEnv."""

    cfg: K1EnvCfg

    def __init__(self, cfg: K1EnvCfg, render_mode=None, **kwargs):
        # cfg is consumed by the base (physics, scene, decimation, episode length...)
        # `kwargs` swallows the gym-registered `env_cfg_entry_point` when `cfg=` is passed.
        super().__init__(cfg, render_mode, **kwargs)

        # --- resolved asset indices ---
        self._base_body_idx = self.robot.body_names.index(self.cfg.asset.base_name)
        self._feet_indices = [self.robot.body_names.index(n) for n in self.cfg.asset.foot_names]
        self._termination_contact_indices = [
            i for i, n in enumerate(self.robot.body_names)
            if any(s in n for s in self.cfg.rewards.terminate_contacts_on)
        ]
        self._penalized_contact_indices = [
            i for i, n in enumerate(self.robot.body_names)
            if any(s in n for s in self.cfg.rewards.penalize_contacts_on)
        ]

        # control timings (step_dt and max_episode_length are read-only properties from DirectRLEnv base class)

        # buffers + reward machinery + domain randomization
        self._initialize_buffers()
        self._prepare_reward_function()
        self._init_domain_randomization()
        if self.cfg.log_csv:
            self._init_csv_logging()

    # ------------------------------------------------------------------ scene
    def _setup_scene(self):
        # Resolve the {ENV_REGEX_NS} template to the scene's regex namespace before
        # creating the Articulation. AssetBase.__init__ passes prim_path verbatim to
        # the spawner, which requires a global path starting with '/'.
        robot_cfg = self.cfg.robot.copy()
        robot_cfg.prim_path = robot_cfg.prim_path.replace("{ENV_REGEX_NS}", self.scene.env_regex_ns)
        # resolve relative USD path against the current working directory (project root)
        if not os.path.isabs(robot_cfg.spawn.usd_path):
            robot_cfg.spawn.usd_path = os.path.abspath(robot_cfg.spawn.usd_path)
        self.robot = Articulation(robot_cfg)
        self.scene.articulations["robot"] = self.robot
        # terrain is created manually from the env-cfg field (canonical DirectRLEnv pattern)
        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self.terrain = self.cfg.terrain.class_type(self.cfg.terrain)
        # clone and replicate
        self.scene.clone_environments(copy_from_source=False)
        # explicit collision filtering for CPU simulation
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[self.cfg.terrain.prim_path])

    # ----------------------------------------------------------- physics step
    def _pre_physics_step(self, actions):
        clip = self.cfg.normalization.clip_actions
        self.actions = torch.clip(actions.clone(), -clip, clip)
        self.dof_targets = self.default_dof_pos + self.cfg.action_scale * self.actions
        self._substep_count = 0

    def _apply_action(self):
        # Legacy action-delay behavior: each env starts applying its new target at
        # a random sub-step `delay_steps`, so actuators update asynchronously.
        i = self._substep_count
        self._substep_count += 1
        self.last_dof_targets[self.delay_steps == i] = self.dof_targets[self.delay_steps == i]
        self.robot.set_joint_position_target(self.last_dof_targets)

    # ------------------------------------------------------------- observations
    def _get_observations(self):
        self._compute_derived_state()

        commands_scale = torch.tensor(
            [
                self.cfg.normalization.lin_vel,              # 0: lin_vel_x
                self.cfg.normalization.lin_vel,              # 1: lin_vel_y
                self.cfg.normalization.ang_vel,              # 2: ang_vel_yaw
                self.cfg.normalization.gait_frequency,       # 3: gait_frequency
                self.cfg.normalization.foot_yaw,             # 4: foot_yaw_L
                self.cfg.normalization.foot_yaw,             # 5: foot_yaw_R
                self.cfg.normalization.body_pitch_target,    # 6: body_pitch_target
                self.cfg.normalization.body_roll_target,     # 7: body_roll_target
                self.cfg.normalization.feet_offset_x_target,  # 8: feet_offset_x_target
                self.cfg.normalization.feet_offset_y_target,  # 9: feet_offset_y_target
            ],
            device=self.device,
        )

        policy = torch.cat(
            (
                self._apply_noise(self.projected_gravity, self.cfg.noise.gravity)
                * self.cfg.normalization.gravity,
                self._apply_noise(self.base_ang_vel, self.cfg.noise.ang_vel)
                * self.cfg.normalization.ang_vel,
                self.commands[:, :10] * commands_scale,
                # NOTE: K1 does NOT mask the gait phase by gait_frequency>0 (differs from T1).
                (torch.cos(2 * torch.pi * self.gait_process)).unsqueeze(-1),
                (torch.sin(2 * torch.pi * self.gait_process)).unsqueeze(-1),
                self._apply_noise(self.dof_pos - self.default_dof_pos, self.cfg.noise.dof_pos)
                * self.cfg.normalization.dof_pos,
                self._apply_noise(self.dof_vel, self.cfg.noise.dof_vel)
                * self.cfg.normalization.dof_vel,
                self.actions,
            ),
            dim=-1,
        )

        critic = torch.cat(
            (
                self.base_mass_scaled,  # [com_x, com_y, com_z, mass_scale] (4)
                self._apply_noise(self.base_lin_vel, self.cfg.noise.lin_vel)
                * self.cfg.normalization.lin_vel,
                self._apply_noise(
                    self.base_pos[:, 2],  # plane terrain: height is always 0
                    self.cfg.noise.height,
                ).unsqueeze(-1),
                self.pushing_forces[:, self._base_body_idx, :] * self.cfg.normalization.push_force,
                self.pushing_torques[:, self._base_body_idx, :] * self.cfg.normalization.push_torque,
            ),
            dim=-1,
        )

        self.obs_policy = policy
        self.extras["privileged_obs"] = critic

        # debug: per-step CSV dump of actions/observations of env 0
        if self.cfg.log_csv:
            self._log_to_csv()

        # update "last" buffers for acc/slip/action-rate rewards (end of step, incl. reset)
        self.last_actions[:] = self.actions
        self.last_dof_vel[:] = self.dof_vel
        self.last_root_vel[:] = torch.cat(
            (self.robot.data.root_lin_vel_w, self.robot.data.root_ang_vel_w), dim=-1
        )
        self.last_feet_pos[:] = self.feet_pos

        return {"policy": policy, "critic": critic}

    # ----------------------------------------------------------------- rewards
    def _get_rewards(self):
        self.rew_buf = torch.zeros(self.num_envs, device=self.device)
        self.extras["rew_terms"] = {}
        for name, fn in zip(self.reward_names, self.reward_functions):
            rew = fn() * self.reward_scales[name]
            self.rew_buf += rew
            self.extras["rew_terms"][name] = rew
        if self.cfg.rewards.only_positive_rewards:
            self.rew_buf = torch.clip(self.rew_buf, min=0.0)
        return self.rew_buf

    # -------------------------------------------------------------- termination
    def _get_dones(self):
        # refresh derived state used by both termination checks and rewards
        self._compute_derived_state()

        terminated = self._check_termination()
        # legacy: time-out when episode_length > ceil(episode_length_s / step_dt)  (i.e. at 1501 steps)
        # NOTE: legacy ALSO flagged command-resample boundaries as time_outs, but those did NOT
        # trigger resets. DirectRLEnv's `truncated` both resets AND is reported as time_outs
        # (rsl_rl wrapper sets extras["time_outs"]=truncated), so we keep only the length cap
        # to preserve the legacy reset behavior.
        truncated = self.episode_length_buf > self.max_episode_length

        # per-step bookkeeping (gait phase, kicks, pushes, command resampling).
        # NOTE: must run AFTER the length check above (resampling advances cmd_resample_time).
        self._process_per_step_events()
        return terminated, truncated

    def _check_termination(self):
        # 1. unwanted contact
        contact = torch.any(
            torch.norm(self.contact_forces[:, self._termination_contact_indices, :], dim=-1) > 1.0,
            dim=1,
        )
        # 2. excessive root velocity
        root_speed_sq = self.robot.data.root_lin_vel_w.square().sum(dim=-1) + \
            self.robot.data.root_ang_vel_w.square().sum(dim=-1)
        vel = root_speed_sq > self.cfg.rewards.terminate_vel
        # 3. base too low (plane terrain: height is always 0)
        height = self.base_pos[:, 2] < \
            self.cfg.rewards.terminate_height
        return contact | vel | height

    # -------------------------------------------------------------------- reset
    def _reset_idx(self, env_ids):
        if len(env_ids) == 0:
            return
        # curriculum update must read the just-finished episode's buffers (episode_length_buf,
        # filtered velocities, commands) BEFORE the base reset zeroes them
        self._update_curriculum(env_ids)
        # base: scene.reset(env_ids) + episode_length_buf[env_ids] = 0
        super()._reset_idx(env_ids)

        # --- reset dofs (with initial-position randomization) ---
        dof_pos = self._apply_randomization(
            self.default_dof_pos[env_ids], self.cfg.randomization.init_dof_pos, "additive", "gaussian"
        )
        dof_vel = torch.zeros_like(dof_pos)
        self.robot.write_joint_state_to_sim(dof_pos, dof_vel, env_ids=env_ids)

        # --- reset root state ---
        root_state = self.default_root_state[env_ids].clone()
        # place at the per-env origin (plane terrain -> grid origins)
        root_state[:, :3] += self.scene.env_origins[env_ids]
        # randomize base xy (uniform additive), keep z on the terrain
        root_state[:, :2] = self._apply_randomization(
            root_state[:, :2], self.cfg.randomization.init_base_pos_xy, "additive", "uniform"
        )
        root_state[:, 2] = self.cfg.asset.init_state_pos[2]  # plane terrain: height is always 0
        # random heading yaw
        yaw = torch.rand(len(env_ids), device=self.device) * 2 * torch.pi
        root_state[:, 3:7] = quat_from_euler_xyz(
            torch.zeros_like(yaw), torch.zeros_like(yaw), yaw
        )
        # random initial planar velocity
        root_state[:, 7:9] = self._apply_randomization(
            torch.zeros(len(env_ids), 2, device=self.device),
            self.cfg.randomization.init_base_lin_vel_xy, "additive", "gaussian",
        )
        root_state[:, 9:13] = 0.0
        self.robot.write_root_pose_to_sim(root_state[:, :7], env_ids=env_ids)
        self.robot.write_root_velocity_to_sim(root_state[:, 7:], env_ids=env_ids)

        # --- reset buffers ---
        # note: use the local tensors we just wrote, not the lazy .data buffers (which are only
        # refreshed at the next scene.update() and would still hold pre-reset values here)
        self.last_dof_targets[env_ids] = dof_pos
        self.last_root_vel[env_ids] = root_state[:, 7:13]
        self.filtered_lin_vel[env_ids] = 0.0
        self.filtered_ang_vel[env_ids] = 0.0
        self.cmd_resample_time[env_ids] = 0
        self.delay_steps[env_ids] = torch.randint(
            0, self.cfg.decimation, (len(env_ids),), device=self.device
        )

        # fresh commands for the reset envs (episode_length_buf == cmd_resample_time == 0)
        self._resample_commands()

    # ------------------------------------------------------- per-step bookkeeping
    def _process_per_step_events(self):
        self.gait_process[:] = torch.fmod(
            self.gait_process + self.step_dt * self.gait_frequency, 1.0
        )
        self._kick_robots()
        self._push_robots()
        self._resample_commands()

    def _kick_robots(self):
        """Random kick: impulse emulated by setting a randomized base velocity."""
        interval = int(np.ceil(self.cfg.randomization.kick_interval_s / self.step_dt))
        if self.common_step_counter % interval == 0:
            root_state = torch.cat(
                (
                    self.robot.data.root_pos_w,
                    self.robot.data.root_quat_w,
                    self._apply_randomization(
                        self.robot.data.root_lin_vel_w, self.cfg.randomization.kick_lin_vel,
                        "additive", "gaussian",
                    ),
                    self._apply_randomization(
                        self.robot.data.root_ang_vel_w, self.cfg.randomization.kick_ang_vel,
                        "additive", "gaussian",
                    ),
                ),
                dim=-1,
            )
            self.robot.write_root_pose_to_sim(root_state[:, :7])
            self.robot.write_root_velocity_to_sim(root_state[:, 7:])

    def _push_robots(self):
        """Random push: body force/torque applied on the base link (local space)."""
        interval = int(np.ceil(self.cfg.randomization.push_interval_s / self.step_dt))
        duration = int(np.ceil(self.cfg.randomization.push_duration_s / self.step_dt))
        base = self._base_body_idx
        if self.common_step_counter % interval == 0:
            self.pushing_forces[:, base, :] = self._apply_randomization(
                torch.zeros_like(self.pushing_forces[:, 0, :]), self.cfg.randomization.push_force,
                "additive", "gaussian",
            )
            self.pushing_torques[:, base, :] = self._apply_randomization(
                torch.zeros_like(self.pushing_torques[:, 0, :]), self.cfg.randomization.push_torque,
                "additive", "gaussian",
            )
        elif self.common_step_counter % interval == duration:
            self.pushing_forces[:, base, :].zero_()
            self.pushing_torques[:, base, :].zero_()

        self.robot.set_external_force_and_torque(
            self.pushing_forces[:, base : base + 1, :],
            self.pushing_torques[:, base : base + 1, :],
            body_ids=[base],
            is_global=False,
        )

    def _resample_commands(self):
        env_ids = (self.episode_length_buf == self.cmd_resample_time).nonzero(as_tuple=False).flatten()
        if len(env_ids) == 0:
            return
        if self.cfg.commands.curriculum:
            self._resample_curriculum_commands(env_ids)
        else:
            self.commands[env_ids, 0] = self._uniform(*self.cfg.commands.lin_vel_x, len(env_ids))
            self.commands[env_ids, 1] = self._uniform(*self.cfg.commands.lin_vel_y, len(env_ids))
            self.commands[env_ids, 2] = self._uniform(*self.cfg.commands.ang_vel_yaw, len(env_ids))
            self.commands[env_ids, 3] = self._uniform(*self.cfg.commands.gait_frequency, len(env_ids))
            self.commands[env_ids, 4] = self._uniform(*self.cfg.commands.foot_yaw_L, len(env_ids))
            self.commands[env_ids, 5] = self._uniform(*self.cfg.commands.foot_yaw_R, len(env_ids))
            self.commands[env_ids, 6] = self._uniform(*self.cfg.commands.body_pitch_target, len(env_ids))
            self.commands[env_ids, 7] = self._uniform(*self.cfg.commands.body_roll_target, len(env_ids))
            self.commands[env_ids, 8] = self._uniform(*self.cfg.commands.feet_offset_x_target, len(env_ids))
            self.commands[env_ids, 9] = self._uniform(*self.cfg.commands.feet_offset_y_target, len(env_ids))

        self.gait_frequency[env_ids] = self.commands[env_ids, 3]
        # a fraction of envs gets "stand still" commands
        still_envs = env_ids[
            torch.randperm(len(env_ids))[: int(self.cfg.commands.still_proportion * len(env_ids))]
        ]
        self.commands[still_envs, :4] = 0.0
        self.gait_frequency[still_envs] = 0.0
        self.cmd_resample_time[env_ids] += torch.randint(
            int(self.cfg.commands.resampling_time_s[0] / self.step_dt),
            int(self.cfg.commands.resampling_time_s[1] / self.step_dt),
            (len(env_ids),),
            device=self.device,
        )

    def _resample_curriculum_commands(self, env_ids):
        grid_idx = torch.multinomial(self.curriculum_prob.flatten(), len(env_ids), replacement=True)
        lin_vel_level = grid_idx % self.curriculum_prob.shape[1] - self.cfg.commands.lin_vel_levels
        ang_vel_level = grid_idx // self.curriculum_prob.shape[1] - self.cfg.commands.ang_vel_levels
        self.env_curriculum_level[env_ids, 0] = lin_vel_level
        self.env_curriculum_level[env_ids, 1] = ang_vel_level
        self.commands[env_ids, 0] = (
            lin_vel_level + self._uniform(-0.5, 0.5, len(env_ids))
        ) * self.cfg.commands.lin_vel_x_resolution
        self.commands[env_ids, 1] = (
            torch.abs(lin_vel_level) * self._uniform(-1.0, 1.0, len(env_ids))
        ) * self.cfg.commands.lin_vel_y_resolution
        self.commands[env_ids, 2] = (
            ang_vel_level + self._uniform(-0.5, 0.5, len(env_ids))
        ) * self.cfg.commands.ang_vel_resolution
        # additional parameters for curriculum mode (kept from the legacy env)
        self.commands[env_ids, 3] = self._uniform(*self.cfg.commands.gait_frequency, len(env_ids))
        self.commands[env_ids, 4] = self._uniform(*self.cfg.commands.foot_yaw_L, len(env_ids))
        self.commands[env_ids, 5] = self._uniform(*self.cfg.commands.foot_yaw_R, len(env_ids))
        self.commands[env_ids, 6] = self._uniform(*self.cfg.commands.body_pitch_target, len(env_ids))
        self.commands[env_ids, 7] = self._uniform(*self.cfg.commands.body_roll_target, len(env_ids))
        self.commands[env_ids, 8] = self._uniform(*self.cfg.commands.feet_offset_x_target, len(env_ids))
        self.commands[env_ids, 9] = self._uniform(*self.cfg.commands.feet_offset_y_target, len(env_ids))

    def _update_curriculum(self, env_ids):
        if not self.cfg.commands.curriculum:
            return
        success = self.episode_length_buf[env_ids] > self.max_episode_length * (
            1 - self.cfg.commands.episode_length_toler
        )
        success &= (
            torch.abs(self.filtered_lin_vel[env_ids, 0] - self.commands[env_ids, 0])
            < self.cfg.commands.lin_vel_x_toler
        )
        success &= (
            torch.abs(self.filtered_lin_vel[env_ids, 1] - self.commands[env_ids, 1])
            < self.cfg.commands.lin_vel_y_toler
        )
        success &= (
            torch.abs(self.filtered_ang_vel[env_ids, 2] - self.commands[env_ids, 2])
            < self.cfg.commands.ang_vel_yaw_toler
        )
        for i in range(len(env_ids)):
            if success[i]:
                x = self.env_curriculum_level[env_ids[i], 0] + self.cfg.commands.lin_vel_levels
                y = self.env_curriculum_level[env_ids[i], 1] + self.cfg.commands.ang_vel_levels
                self.curriculum_prob[x, y] += self.cfg.commands.update_rate
                if x > 0:
                    self.curriculum_prob[x - 1, y] += self.cfg.commands.update_rate
                if x < self.curriculum_prob.shape[0] - 1:
                    self.curriculum_prob[x + 1, y] += self.cfg.commands.update_rate
                if y > 0:
                    self.curriculum_prob[x, y - 1] += self.cfg.commands.update_rate
                if y < self.curriculum_prob.shape[1] - 1:
                    self.curriculum_prob[x, y + 1] += self.cfg.commands.update_rate
        self.curriculum_prob.clamp_(max=1.0)

    # ----------------------------------------------------------- derived state
    def _compute_derived_state(self):
        root_pos = self.robot.data.root_pos_w
        root_quat = self.robot.data.root_quat_w
        root_lin = self.robot.data.root_lin_vel_w
        root_ang = self.robot.data.root_ang_vel_w

        self.base_pos = root_pos
        self.base_quat = root_quat
        self.base_lin_vel = quat_rotate_inverse(root_quat, root_lin)
        self.base_ang_vel = quat_rotate_inverse(root_quat, root_ang)
        self.projected_gravity = quat_rotate_inverse(
            root_quat, self.gravity_vec.unsqueeze(0).expand(self.num_envs, -1)
        )

        # exponential smoothing of the base velocity
        fw = self.cfg.normalization.filter_weight
        self.filtered_lin_vel[:] = self.base_lin_vel * fw + self.filtered_lin_vel * (1.0 - fw)
        self.filtered_ang_vel[:] = self.base_ang_vel * fw + self.filtered_ang_vel * (1.0 - fw)

        self.dof_pos = self.robot.data.joint_pos
        self.dof_vel = self.robot.data.joint_vel
        self.torques = self.robot.data.applied_torque
        # contact forces: use zeros (ContactReporter API differs across Isaac Lab versions;
        # collision penalty is effectively disabled until a compatible sensor is wired in)
        self.contact_forces = torch.zeros(
            self.num_envs, self.robot.num_bodies, 3, device=self.device
        )

        self._refresh_feet_state()

    def _refresh_feet_state(self):
        self.feet_pos[:] = self.robot.data.body_link_pos_w[:, self._feet_indices]
        self.feet_quat[:] = self.robot.data.body_link_quat_w[:, self._feet_indices]

        roll, pitch, yaw = euler_xyz_from_quat(self.feet_quat.reshape(-1, 4))
        roll = roll.reshape(self.num_envs, -1)
        pitch = pitch.reshape(self.num_envs, -1)
        yaw = yaw.reshape(self.num_envs, -1)
        self.feet_roll[:] = (roll + torch.pi) % (2 * torch.pi) - torch.pi
        self.feet_pitch[:] = (pitch + torch.pi) % (2 * torch.pi) - torch.pi
        self.feet_yaw[:] = (yaw + torch.pi) % (2 * torch.pi) - torch.pi

        # foot yaw relative to the trunk
        _, _, base_yaw = euler_xyz_from_quat(self.base_quat)
        self.feet_yaw_rel[:] = (self.feet_yaw - base_yaw.unsqueeze(-1) + torch.pi) % (2 * torch.pi) - torch.pi

        # ground contact: any of the 4 foot-edge points dips below the terrain
        num_edges = self._feet_edge_pos.shape[0]
        edge_rel = self._feet_edge_pos.unsqueeze(0).unsqueeze(0).expand(
            self.num_envs, len(self._feet_indices), -1, -1
        )
        feet_pos_exp = self.feet_pos.unsqueeze(2).expand(-1, -1, num_edges, -1)
        feet_quat_exp = self.feet_quat.unsqueeze(2).expand(-1, -1, num_edges, -1).reshape(-1, 4)
        edge_world = feet_pos_exp + quat_rotate(feet_quat_exp, edge_rel.reshape(-1, 3)).reshape(
            self.num_envs, len(self._feet_indices), num_edges, 3
        )
        # plane terrain: ground height is always 0; contact if any foot-edge dips below 0.01
        self.feet_contact[:] = (edge_world[..., 2] < 0.01).any(dim=-1)

    # ------------------------------------------------------------------ rewards
    def _reward_survival(self):
        return torch.ones(self.num_envs, dtype=torch.float, device=self.device)

    def _reward_tracking_lin_vel_x(self):
        return torch.exp(-torch.square(self.commands[:, 0] - self.filtered_lin_vel[:, 0]) / self.cfg.rewards.tracking_sigma)

    def _reward_tracking_lin_vel_y(self):
        return torch.exp(-torch.square(self.commands[:, 1] - self.filtered_lin_vel[:, 1]) / self.cfg.rewards.tracking_sigma)

    def _reward_tracking_ang_vel(self):
        return torch.exp(-torch.square(self.commands[:, 2] - self.filtered_ang_vel[:, 2]) / self.cfg.rewards.tracking_sigma)

    def _reward_speed_bonus(self):
        # extra reward for actually reaching high commanded speed (soccer sprint)
        speed_cmd = torch.abs(self.commands[:, 0])
        achieved_speed = torch.abs(self.filtered_lin_vel[:, 0])
        speed_ratio = torch.clamp(achieved_speed / (speed_cmd + 1e-6), min=0.0, max=1.0)
        return speed_ratio * (speed_cmd > self.cfg.rewards.speed_bonus_threshold).float()

    def _reward_base_height(self):
        base_height = self.base_pos[:, 2]  # plane terrain: height is always 0
        return torch.square(base_height - self.cfg.rewards.base_height_target)

    def _reward_collision(self):
        return torch.sum(torch.norm(self.contact_forces[:, self._penalized_contact_indices, :], dim=-1) > 1.0, dim=-1)

    def _reward_lin_vel_z(self):
        return torch.square(self.filtered_lin_vel[:, 2])

    def _reward_ang_vel_xy(self):
        return torch.sum(torch.square(self.base_ang_vel[:, :2]), dim=-1)

    def _reward_orientation(self):
        # track body pitch / roll targets from the commands
        roll_all, pitch_all, _ = euler_xyz_from_quat(self.base_quat)
        roll_norm = (roll_all + torch.pi) % (2 * torch.pi) - torch.pi
        pitch_norm = (pitch_all + torch.pi) % (2 * torch.pi) - torch.pi
        target_pitch = self.commands[:, 6]
        target_roll = self.commands[:, 7]
        return torch.square(roll_norm - target_roll) + torch.square(pitch_norm - target_pitch)

    def _reward_torques(self):
        return torch.sum(torch.square(self.torques), dim=-1)

    def _reward_torque_tiredness(self):
        return torch.sum(torch.square(self.torques / self.torque_limits).clip(max=1.0), dim=-1)

    def _reward_power(self):
        return torch.sum((self.torques * self.dof_vel).clip(min=0.0), dim=-1)

    def _reward_dof_vel(self):
        return torch.sum(torch.square(self.dof_vel), dim=-1)

    def _reward_dof_acc(self):
        return torch.sum(torch.square((self.last_dof_vel - self.dof_vel) / self.step_dt), dim=-1)

    def _reward_root_acc(self):
        root_vel = torch.cat((self.robot.data.root_lin_vel_w, self.robot.data.root_ang_vel_w), dim=-1)
        return torch.sum(torch.square((self.last_root_vel - root_vel) / self.step_dt), dim=-1)

    def _reward_action_rate(self):
        return torch.sum(torch.square(self.last_actions - self.actions), dim=-1)

    def _reward_dof_pos_limits(self):
        # joint_pos_limits: (num_envs, num_joints, 2) -- limits are identical across envs
        limits = self.dof_pos_limits[0]
        lower = limits[:, 0] + 0.5 * (1 - self.cfg.rewards.soft_dof_pos_limit) * (
            limits[:, 1] - limits[:, 0]
        )
        upper = limits[:, 1] - 0.5 * (1 - self.cfg.rewards.soft_dof_pos_limit) * (
            limits[:, 1] - limits[:, 0]
        )
        return torch.sum(((self.dof_pos < lower) | (self.dof_pos > upper)).float(), dim=-1)

    def _reward_dof_vel_limits(self):
        return torch.sum(
            (torch.abs(self.dof_vel) - self.dof_vel_limits * self.cfg.rewards.soft_dof_vel_limit).clip(min=0.0, max=1.0),
            dim=-1,
        )

    def _reward_torque_limits(self):
        return torch.sum(
            (torch.abs(self.torques) - self.torque_limits * self.cfg.rewards.soft_torque_limit).clip(min=0.0),
            dim=-1,
        )

    def _reward_feet_slip(self):
        return (
            torch.sum(
                torch.square((self.last_feet_pos - self.feet_pos) / self.step_dt).sum(dim=-1) * self.feet_contact.float(),
                dim=-1,
            )
            * (self.episode_length_buf > 1).float()
        )

    def _reward_feet_vel_z(self):
        return torch.sum(torch.square((self.last_feet_pos - self.feet_pos) / self.step_dt)[:, :, 2], dim=-1)

    def _reward_feet_roll(self):
        return torch.sum(torch.square(self.feet_roll), dim=-1)

    def _reward_feet_pitch(self):
        return torch.sum(torch.square(self.feet_pitch), dim=-1)

    def _reward_feet_yaw_diff(self):
        # track the commanded difference between the two feet yaws
        commanded_diff = self.commands[:, 5] - self.commands[:, 4]
        actual_diff = self.feet_yaw_rel[:, 1] - self.feet_yaw_rel[:, 0]
        diff_error = (actual_diff - commanded_diff + torch.pi) % (2 * torch.pi) - torch.pi
        return torch.square(diff_error)

    def _reward_feet_yaw_mean(self):
        # track the commanded mean foot yaw
        commanded_mean = (self.commands[:, 5] + self.commands[:, 4]) * 0.5
        actual_mean = self.feet_yaw_rel.mean(dim=-1)
        mean_error = (actual_mean - commanded_mean + torch.pi) % (2 * torch.pi) - torch.pi
        return torch.square(mean_error)

    def _reward_foot_yaw_L(self):
        error = self.feet_yaw_rel[:, 0] - self.commands[:, 4]
        return torch.square(error)

    def _reward_foot_yaw_R(self):
        error = self.feet_yaw_rel[:, 1] - self.commands[:, 5]
        return torch.square(error)

    def get_feet_offset(self):
        """Feet x/y offsets in robot coordinates (right - left); y-offset is relative."""
        _, _, base_yaw = euler_xyz_from_quat(self.base_quat)
        feet_x_offset = (
            torch.cos(base_yaw) * (self.feet_pos[:, 0, 0] - self.feet_pos[:, 1, 0])
            + torch.sin(base_yaw) * (self.feet_pos[:, 0, 1] - self.feet_pos[:, 1, 1])
        )
        feet_y_offset = (
            -torch.sin(base_yaw) * (self.feet_pos[:, 0, 0] - self.feet_pos[:, 1, 0])
            + torch.cos(base_yaw) * (self.feet_pos[:, 0, 1] - self.feet_pos[:, 1, 1])
        )
        feet_y_offset = feet_y_offset - self.cfg.rewards.feet_distance_ref
        return feet_x_offset, feet_y_offset

    def _reward_feet_offset_x(self):
        feet_x_offset, _ = self.get_feet_offset()
        x_error = feet_x_offset - self.commands[:, 8]
        x_reward = torch.clip(torch.abs(x_error), min=0.0, max=0.1)
        forward_vel = self.commands[:, 0]
        max_forward_vel = max(abs(self.cfg.commands.lin_vel_x[0]), abs(self.cfg.commands.lin_vel_x[1]))
        vel_scale = torch.clamp((1.0 - torch.abs(forward_vel) / max_forward_vel) ** 2, min=0.0, max=1.0)
        return x_reward * vel_scale

    def _reward_feet_offset_y(self):
        _, feet_y_offset = self.get_feet_offset()
        target_y_offset = self.commands[:, 9]
        y_error = feet_y_offset - target_y_offset
        y_reward = torch.clip(torch.abs(y_error), min=0.0, max=0.1)
        lateral_vel = self.commands[:, 1]
        max_lateral_vel = max(abs(self.cfg.commands.lin_vel_y[0]), abs(self.cfg.commands.lin_vel_y[1]))
        vel_scale = torch.clamp((1.0 - torch.abs(lateral_vel) / max_lateral_vel) ** 2, min=0.0, max=1.0)
        return y_reward * vel_scale

    def _reward_feet_swing(self):
        left_swing = (torch.abs(self.gait_process - 0.25) < 0.5 * self.cfg.rewards.swing_period) & (
            self.gait_frequency > 1.0e-8
        )
        right_swing = (torch.abs(self.gait_process - 0.75) < 0.5 * self.cfg.rewards.swing_period) & (
            self.gait_frequency > 1.0e-8
        )
        return (left_swing & ~self.feet_contact[:, 0]).float() + (right_swing & ~self.feet_contact[:, 1]).float()

    # ------------------------------------------------------------ randomization
    def _init_domain_randomization(self):
        """One-time per-env randomization of joint PD/friction and body mass/COM."""
        num_joints = self.robot.num_joints
        num_bodies = self.robot.num_bodies

        # --- joint stiffness / damping / friction (implicit actuators) ---
        self.dof_stiffness = self.robot.data.default_joint_stiffness.clone()
        self.dof_damping = self.robot.data.default_joint_damping.clone()
        self.dof_friction = self.robot.data.default_joint_friction_coeff.clone()

        stiffness_scale = self._apply_randomization(
            torch.ones(self.num_envs, num_joints, device=self.device),
            self.cfg.randomization.dof_stiffness, "scaling", "uniform",
        )
        damping_scale = self._apply_randomization(
            torch.ones(self.num_envs, num_joints, device=self.device),
            self.cfg.randomization.dof_damping, "scaling", "uniform",
        )
        friction_noise = self._apply_randomization(
            torch.zeros(self.num_envs, num_joints, device=self.device),
            self.cfg.randomization.dof_friction, "additive", "uniform",
        )
        self.dof_stiffness = self.dof_stiffness * stiffness_scale
        self.dof_damping = self.dof_damping * damping_scale
        self.dof_friction = self.dof_friction + friction_noise
        self._write_joint_properties_to_sim()

        # --- body mass / COM (recorded into privileged obs) ---
        # uses the physx view accessors, same as isaaclab.envs.mdp.randomize_rigid_body_com
        masses = self._as_tensor(self.robot.root_physx_view.get_masses())  # (num_envs, num_bodies)
        coms = self._as_tensor(self.robot.root_physx_view.get_coms())      # (num_envs, num_bodies, 3)
        base = self._base_body_idx

        base_mass_scale = self._apply_randomization(
            torch.ones(self.num_envs, device=self.device), self.cfg.randomization.base_mass,
            "scaling", "uniform",
        )
        base_com_noise = self._apply_randomization(
            torch.zeros(self.num_envs, 3, device=self.device), self.cfg.randomization.base_com,
            "additive", "uniform",
        )
        other_mass_scale = self._apply_randomization(
            torch.ones(self.num_envs, num_bodies, device=self.device), self.cfg.randomization.other_mass,
            "scaling", "uniform",
        )
        other_com_noise = self._apply_randomization(
            torch.zeros(self.num_envs, num_bodies, 3, device=self.device), self.cfg.randomization.other_com,
            "additive", "uniform",
        )
        other_mask = torch.ones(num_bodies, dtype=torch.bool, device=self.device)
        other_mask[base] = False

        masses[:, base] *= base_mass_scale
        coms[:, base, :3] += base_com_noise
        masses[:, other_mask] *= other_mass_scale[:, other_mask]
        coms[:, other_mask, :3] += other_com_noise[:, other_mask]

        self.base_mass_scaled[:, :3] = base_com_noise
        self.base_mass_scaled[:, 3] = base_mass_scale
        self._write_body_mass_com_to_sim(masses, coms)

    def _write_joint_properties_to_sim(self):
        # Isaac Lab >= 2.2 uses write_*_to_sim; older minor versions used set_*
        if hasattr(self.robot, "write_joint_stiffness_to_sim"):
            self.robot.write_joint_stiffness_to_sim(self.dof_stiffness)
            self.robot.write_joint_damping_to_sim(self.dof_damping)
            self.robot.write_joint_friction_coefficient_to_sim(self.dof_friction)
        elif hasattr(self.robot, "set_joint_stiffness"):
            self.robot.set_joint_stiffness(self.dof_stiffness)
            self.robot.set_joint_damping(self.dof_damping)
            self.robot.set_joint_friction_coefficients(self.dof_friction)
        else:
            print("[K1Env] Warning: joint PD/friction randomization not available; skipped.")

    def _write_body_mass_com_to_sim(self, masses, coms):
        """Write randomized per-body masses / COMs through the physx view."""
        # Isaac Lab 2.3.0 set_masses/set_coms require CPU tensors + indices.
        env_ids = torch.arange(self.num_envs, device="cpu")
        self.robot.root_physx_view.set_masses(masses.cpu(), env_ids)
        self.robot.root_physx_view.set_coms(coms.cpu(), env_ids)

    # ------------------------------------------------------------- csv logging
    def _init_csv_logging(self):
        """Per-step CSV dump of the first env's actions/observations (debug)."""
        log_dir = "logs"
        os.makedirs(log_dir, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        self.actions_csv_path = os.path.join(log_dir, f"k1_actions_env0_{timestamp}.csv")
        self.actions_csv_file = open(self.actions_csv_path, "w", newline="")
        self.actions_csv_writer = csv.writer(self.actions_csv_file)
        self.actions_csv_writer.writerow([f"act_{i}" for i in range(self.cfg.action_space)])

        self.obs_csv_path = os.path.join(log_dir, f"k1_observations_env0_{timestamp}.csv")
        self.obs_csv_file = open(self.obs_csv_path, "w", newline="")
        self.obs_csv_writer = csv.writer(self.obs_csv_file)
        self.obs_csv_writer.writerow([f"obs_{i}" for i in range(self.cfg.observation_space)])
        print(f"[K1Env] CSV logging initialized:\n  actions: {self.actions_csv_path}\n  obs:     {self.obs_csv_path}")

    def _log_to_csv(self):
        self.actions_csv_writer.writerow(self.actions[0].cpu().numpy())
        self.actions_csv_file.flush()
        self.obs_csv_writer.writerow(self.obs_policy[0].cpu().numpy())
        self.obs_csv_file.flush()

    def close_csv_files(self):
        for attr in ("actions_csv_file", "obs_csv_file"):
            f = getattr(self, attr, None)
            if f is not None and not f.closed:
                f.close()

    def __del__(self):
        self.close_csv_files()

    # ------------------------------------------------------------------ helpers
    def _initialize_buffers(self):
        self.gravity_vec = torch.tensor([0.0, 0.0, -1.0], device=self.device)
        self._feet_edge_pos = torch.tensor(self.cfg.asset.feet_edge_pos, device=self.device, dtype=torch.float)

        self.actions = torch.zeros((self.num_envs, self.cfg.action_space), device=self.device)
        self.last_actions = torch.zeros_like(self.actions)
        self.dof_targets = self.robot.data.default_joint_pos.clone()
        self.last_dof_targets = self.robot.data.default_joint_pos.clone()
        self.delay_steps = torch.randint(0, self.cfg.decimation, (self.num_envs,), device=self.device)
        self._substep_count = 0

        self.default_dof_pos = self.robot.data.default_joint_pos.clone()
        self.default_root_state = self.robot.data.default_root_state.clone()
        self.dof_pos_limits = self.robot.data.joint_pos_limits  # (num_envs, num_joints, 2)
        self.dof_vel_limits = self.robot.data.joint_vel_limits  # (num_envs, num_joints)
        self.torque_limits = self.robot.data.joint_effort_limits  # (num_envs, num_joints)

        self.commands = torch.zeros(
            (self.num_envs, self.cfg.commands.num_commands), device=self.device
        )
        self.gait_frequency = torch.zeros(self.num_envs, device=self.device)
        self.gait_process = torch.zeros(self.num_envs, device=self.device)
        self.cmd_resample_time = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        self.filtered_lin_vel = torch.zeros_like(self.robot.data.root_lin_vel_w)
        self.filtered_ang_vel = torch.zeros_like(self.robot.data.root_ang_vel_w)
        self.last_root_vel = torch.zeros((self.num_envs, 6), device=self.device)

        self.feet_pos = torch.zeros((self.num_envs, len(self._feet_indices), 3), device=self.device)
        self.feet_quat = torch.zeros((self.num_envs, len(self._feet_indices), 4), device=self.device)
        self.feet_roll = torch.zeros((self.num_envs, len(self._feet_indices)), device=self.device)
        self.feet_pitch = torch.zeros_like(self.feet_roll)
        self.feet_yaw = torch.zeros_like(self.feet_roll)
        self.feet_yaw_rel = torch.zeros_like(self.feet_roll)
        self.feet_contact = torch.zeros(
            (self.num_envs, len(self._feet_indices)), dtype=torch.bool, device=self.device
        )
        self.last_feet_pos = torch.zeros_like(self.feet_pos)

        self.pushing_forces = torch.zeros((self.num_envs, self.robot.num_bodies, 3), device=self.device)
        self.pushing_torques = torch.zeros_like(self.pushing_forces)
        self.base_mass_scaled = torch.zeros((self.num_envs, 4), device=self.device)

        self.last_dof_vel = torch.zeros_like(self.robot.data.joint_vel)
        self.torques = torch.zeros_like(self.robot.data.joint_vel)
        self.contact_forces = torch.zeros(
            (self.num_envs, self.robot.num_bodies, 3), device=self.device
        )

        # curriculum bookkeeping (unused while cfg.commands.curriculum == False)
        self.curriculum_prob = torch.zeros(
            (2 * self.cfg.commands.lin_vel_levels + 1, 2 * self.cfg.commands.ang_vel_levels + 1),
            device=self.device,
        )
        self.curriculum_prob[
            self.cfg.commands.lin_vel_levels, self.cfg.commands.ang_vel_levels
        ] = 1.0
        self.env_curriculum_level = torch.zeros(
            (self.num_envs, 2), dtype=torch.long, device=self.device
        )

    def _prepare_reward_function(self):
        self.reward_scales = {
            k: v * self.step_dt for k, v in self.cfg.rewards.scales.items() if v != 0.0
        }
        self.reward_functions = []
        self.reward_names = []
        for name, _scale in self.reward_scales.items():
            self.reward_names.append(name)
            self.reward_functions.append(getattr(self, "_reward_" + name))

    def _apply_randomization(self, tensor, range_, operation, distribution):
        """Port of the legacy `apply_randomization` helper (range = [mu/lower, var/upper])."""
        if operation == "additive":
            if distribution == "gaussian":
                noise = range_[0] + range_[1] * torch.randn_like(tensor)
            elif distribution == "uniform":
                noise = range_[0] + (range_[1] - range_[0]) * torch.rand_like(tensor)
            else:
                raise ValueError(f"Invalid distribution: {distribution}")
            return tensor + noise
        elif operation == "scaling":
            if distribution == "gaussian":
                scale = range_[0] + range_[1] * torch.randn_like(tensor)
            elif distribution == "uniform":
                scale = range_[0] + (range_[1] - range_[0]) * torch.rand_like(tensor)
            else:
                raise ValueError(f"Invalid distribution: {distribution}")
            return tensor * scale
        raise ValueError(f"Invalid operation: {operation}")

    def _apply_noise(self, tensor, range_):
        """Shortcut for gaussian additive observation noise (range = [mean, std])."""
        return self._apply_randomization(tensor, range_, "additive", "gaussian")

    def _uniform(self, lo, hi, n):
        return torch.rand(n, device=self.device) * (hi - lo) + lo

    def _as_tensor(self, x):
        """Coerce a physx-view getter result (torch or numpy) into a torch tensor on the sim device."""
        if isinstance(x, torch.Tensor):
            return x.clone().to(self.device)
        return torch.as_tensor(x, dtype=torch.float32, device=self.device)
