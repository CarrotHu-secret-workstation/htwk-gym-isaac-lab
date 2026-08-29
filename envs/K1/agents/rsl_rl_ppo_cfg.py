# Copyright (c) 2026 HTWK Gym -> Isaac Lab 2.3.0 migration.
# rsl_rl PPO configuration for the K1 ParameterWalk task.
#
# Values are mapped 1:1 from the legacy `envs/K1/Parameter_Walk.yaml`
# (runner + algorithm sections), adapted to the rsl_rl API used by
# Isaac Lab 2.3.0:
#
#   legacy runner.horizon_length = 48   -> num_steps_per_env
#   legacy runner.mini_epochs    = 20   -> num_learning_epochs
#   legacy runner.save_interval  = 100  -> save_interval
#   legacy algorithm.learning_rate=3e-4 -> learning_rate
#   legacy algorithm.gamma       = 0.995-> gamma
#   legacy algorithm.lam         = 0.95 -> lam
#   legacy algorithm.entropy_coef=0.005 -> entropy_coef
#   legacy algorithm.desired_kl  = 0.01 -> desired_kl
#
# Notes:
#   - The legacy `bound_coef` / `symmetric_coef` were custom humanoid-gym
#     runner features; rsl_rl has no `bound_coef`, and symmetric training
#     would require a task-specific RslRlSymmetryCfg (out of scope). Dropped.
#   - The asymmetric critic uses the env's privileged observations: the env
#     returns {"policy": 54-d, "critic": 14-d} and the RslRlVecEnvWrapper +
#     rsl_rl runner handle the split automatically.
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class K1ParameterWalkPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 48
    max_iterations = 20000
    save_interval = 100
    experiment_name = "K1_parameter_walk"
    # Asymmetric critic: the env returns {"policy": 54-d, "critic": 14-d} and we map
    # them explicitly to the rsl_rl observation sets (avoids relying on the automatic
    # resolution of a MISSING obs_groups value).
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    # (rsl_rl defaults are kept for the rest: batch_size, log_interval, ...)

    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )

    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=20,
        num_mini_batches=4,
        learning_rate=3.0e-4,
        schedule="adaptive",
        gamma=0.995,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
