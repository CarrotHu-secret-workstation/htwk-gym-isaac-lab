# Copyright (c) 2026 HTWK Gym -> Isaac Lab 2.3.0 migration.
# Play (evaluate) a trained K1 ParameterWalk policy with rsl_rl.
#
# Usage (on the Isaac Lab host, from the repo root):
#   isaaclab.bat -p scripts/play.py --load_run=2026-08-28_12-00-00            # newest checkpoint
#   isaaclab.bat -p scripts/play.py --load_run=... --load_checkpoint=model_500.pt
#   isaaclab.bat -p scripts/play.py --load_run=... --num_envs=4 --video
#
# The trained policy is also exported to TorchScript (.pt) and ONNX (.onnx)
# under the run's "exported" folder (used by deploy/).
"""Play a trained K1 ParameterWalk policy with RSL-RL (Isaac Lab 2.3.0)."""
import argparse
import os
import time

from isaaclab.app import AppLauncher

# ---- CLI arguments -----------------------------------------------------
parser = argparse.ArgumentParser(description="Play a trained K1 ParameterWalk policy.")
parser.add_argument("--task", type=str, default="K1-ParameterWalk-v0", help="Name of the task.")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--seed", type=int, default=42, help="Seed used for the environment.")
parser.add_argument("--load_run", type=str, default=None, help="Run directory name to load from.")
parser.add_argument("--load_checkpoint", type=str, default=None, help="Checkpoint file name to load from.")
parser.add_argument("--real_time", action="store_true", default=False, help="Run in real-time if possible.")
parser.add_argument("--video", action="store_true", default=False, help="Record a video of the run.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# ---- launch Isaac Sim --------------------------------------------------
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ---- imports (after launching the app) ---------------------------------
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from rsl_rl.runners import OnPolicyRunner  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, export_policy_as_jit, export_policy_as_onnx  # noqa: E402

import envs  # noqa: E402,F401  (registers the gym task)
from envs import K1EnvCfg  # noqa: E402
from envs.K1.agents.rsl_rl_ppo_cfg import K1ParameterWalkPPORunnerCfg  # noqa: E402


def get_checkpoint_path(log_root_path, load_run, load_checkpoint):
    """Locate a model_*.pt checkpoint inside a specific run directory."""
    run_dir = os.path.join(log_root_path, load_run)
    if load_checkpoint:
        checkpoint = os.path.join(run_dir, load_checkpoint)
    else:
        checkpoints = [f for f in os.listdir(run_dir) if f.startswith("model_") and f.endswith(".pt")]
        if not checkpoints:
            raise FileNotFoundError(f"No checkpoints found in directory: {run_dir}")
        checkpoint = os.path.join(run_dir, max(checkpoints, key=lambda f: int(f.split("_")[-1].split(".")[0])))
    return checkpoint


def main():
    # ---- configuration -------------------------------------------------
    env_cfg = K1EnvCfg()
    agent_cfg = K1ParameterWalkPPORunnerCfg()

    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    env_cfg.seed = args_cli.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # ---- locate the checkpoint ------------------------------------------
    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    resume_path = get_checkpoint_path(log_root_path, args_cli.load_run, args_cli.load_checkpoint)
    log_dir = os.path.dirname(resume_path)
    env_cfg.log_dir = log_dir

    # ---- create environment ---------------------------------------------
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    if args_cli.video:
        env = gym.wrappers.RecordVideo(
            env,
            video_folder=os.path.join(log_dir, "videos", "play"),
            step_trigger=lambda step: step == 0,
            video_length=args_cli.video_length,
            disable_logger=True,
        )
        print("[INFO] Recording videos during play.")

    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    # ---- load the policy --------------------------------------------------
    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    # export to torchscript / onnx for deployment
    # note: attribute names changed across rsl_rl versions, so probe all of them
    try:
        policy_nn = runner.alg.policy  # rsl_rl 3.0.x (Isaac Lab 2.3)
    except AttributeError:
        try:
            policy_nn = runner.alg.actor_critic  # rsl_rl <= 2.2
        except AttributeError:
            policy_nn = runner.alg.get_policy()  # rsl_rl >= 3.1
    normalizer = None
    for attr in ("actor_obs_normalizer", "student_obs_normalizer", "obs_normalizer"):
        if hasattr(policy_nn, attr):
            normalizer = getattr(policy_nn, attr)
            break

    export_model_dir = os.path.join(log_dir, "exported")
    export_policy_as_jit(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.pt")
    export_policy_as_onnx(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.onnx")
    print(f"[INFO] Exported policy to: {export_model_dir}")

    # ---- simulate ----------------------------------------------------------
    dt = env.unwrapped.step_dt
    obs = env.get_observations()
    timestep = 0
    while simulation_app.is_running():
        start_time = time.time()
        with torch.inference_mode():
            actions = policy(obs)
            obs, _, _, _ = env.step(actions)
        if args_cli.video:
            timestep += 1
            if timestep == args_cli.video_length:
                break
        # time delay for real-time evaluation
        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
