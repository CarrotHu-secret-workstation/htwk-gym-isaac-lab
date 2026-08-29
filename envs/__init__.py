"""Gym task registration for the HTWK Gym (Isaac Lab 2.3.0 DirectRLEnv) tasks.

Only the K1 soccer-gait task is migrated so far. Registering the environment makes
it available via::

    gym.make("K1-ParameterWalk-v0", cfg=K1EnvCfg(), render_mode=None)

The `cfg` keyword is passed directly to the env constructor (Isaac Lab DirectRLEnv
pattern); the `env_cfg_entry_point` kwarg is provided for hydra-based workflows.
"""
import gymnasium as gym

from .K1.parameter_walk_env import ParameterWalkEnv
from .K1.parameter_walk_env_cfg import K1EnvCfg

gym.register(
    id="K1-ParameterWalk-v0",
    entry_point="envs.K1.parameter_walk_env:ParameterWalkEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "envs.K1.parameter_walk_env_cfg:K1EnvCfg",
    },
)

__all__ = ["ParameterWalkEnv", "K1EnvCfg"]
