#!/usr/bin/env python3
"""
Export trained PyTorch model to TorchScript format for deployment.

Usage:
    python export_model.py --task T1/BaseWalk
    python export_model.py --task T1/BaseWalk --checkpoint logs/T1/BaseWalk/.../model_1000.pth
    python export_model.py --task T1/BaseWalk --checkpoint=-1 --output my_model.pt

The script exports only the actor network (policy) to a JIT-optimized .pt file
that can be loaded with torch.jit.load() for inference on robots or in deployment.
"""

import os
import glob
import yaml
import argparse
import torch
from utils.model import ActorCritic


def get_robot_type(task_name):
    """Determine robot type from task name.

    Args:
        task_name: Name of the task (e.g., "T1/BaseWalk", "K1/ParameterWalk")

    Returns:
        Robot type string: "K1", "T1", or "Unknown"
    """
    if task_name.startswith("K1"):
        return "K1"
    elif task_name.startswith("T1"):
        return "T1"
    else:
        return "Unknown"


def find_latest_checkpoint(task_name):
    """Find the most recent checkpoint for a given task.

    Searches in the following order:
    1. logs/<robot_type>/<task_name>/**/*.pth
    2. logs/<robot_type>/**/*.pth
    3. logs/**/*.pth

    Args:
        task_name: Name of the task

    Returns:
        Path to the latest checkpoint file

    Raises:
        FileNotFoundError: If no checkpoint files are found
    """
    robot_type = get_robot_type(task_name)

    # First try: exact task in robot-specific folder
    task_log_pattern = os.path.join("logs", robot_type, task_name, "**", "*.pth")
    task_models = sorted(glob.glob(task_log_pattern, recursive=True), key=os.path.getmtime)

    if task_models:
        return task_models[-1]

    # Second try: any task in robot-specific folder
    robot_log_pattern = os.path.join("logs", robot_type, "**", "*.pth")
    robot_models = sorted(glob.glob(robot_log_pattern, recursive=True), key=os.path.getmtime)

    if robot_models:
        return robot_models[-1]

    # Fallback: all logs if no robot-specific models found
    all_models = sorted(
        glob.glob(os.path.join("logs", "**", "*.pth"), recursive=True),
        key=os.path.getmtime
    )
    if not all_models:
        raise FileNotFoundError(
            f"No model checkpoints found in 'logs/' directory for task '{task_name}'. "
            f"Please train a model first or specify --checkpoint explicitly."
        )
    return all_models[-1]


def resolve_checkpoint_path(cfg, task_name, checkpoint_arg=None):
    """Resolve the checkpoint path from config, CLI argument, or auto-discovery.

    Args:
        cfg: Configuration dictionary loaded from YAML
        task_name: Name of the task
        checkpoint_arg: Optional checkpoint path from command line

    Returns:
        Resolved checkpoint path string

    Raises:
        FileNotFoundError: If no checkpoint can be resolved or found
    """
    # CLI argument overrides config file
    if checkpoint_arg is not None:
        cfg["basic"]["checkpoint"] = checkpoint_arg

    checkpoint = cfg["basic"]["checkpoint"]

    # Handle unset or "-1" (auto-find latest)
    if not checkpoint or checkpoint == "-1" or checkpoint == -1:
        checkpoint = find_latest_checkpoint(task_name)
        cfg["basic"]["checkpoint"] = checkpoint

    # Validate the resolved path exists
    if not os.path.isfile(checkpoint):
        raise FileNotFoundError(
            f"Checkpoint file not found: '{checkpoint}'. "
            f"Please check the path or use --checkpoint to specify a valid model file."
        )

    return checkpoint


def load_config(task_name):
    """Load task configuration from YAML file.

    Args:
        task_name: Name of the task

    Returns:
        Configuration dictionary

    Raises:
        FileNotFoundError: If config file doesn't exist
    """
    cfg_file = os.path.join("envs", f"{task_name}.yaml")
    if not os.path.isfile(cfg_file):
        raise FileNotFoundError(
            f"Config file not found: '{cfg_file}'. "
            f"Please check that the task name is correct."
        )
    with open(cfg_file, "r", encoding="utf-8") as f:
        return yaml.load(f.read(), Loader=yaml.FullLoader)


def export_model(checkpoint_path, cfg, output_path=None):
    """Load model from checkpoint and export actor to TorchScript.

    Args:
        checkpoint_path: Path to the .pth checkpoint file
        cfg: Configuration dictionary with env dimensions
        output_path: Optional custom output path. Defaults to checkpoint path with .pt extension.

    Returns:
        Path to the exported .pt file
    """
    # Build model architecture
    model = ActorCritic(
        cfg["env"]["num_actions"],
        cfg["env"]["num_observations"],
        cfg["env"]["num_privileged_obs"]
    )

    # Load weights
    print(f"Loading model from {checkpoint_path}")
    model_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(model_dict["model"])

    # Export actor network
    model.eval()
    script_module = torch.jit.script(model.actor)

    if output_path is None:
        output_path = os.path.splitext(checkpoint_path)[0] + ".pt"

    script_module.save(output_path)
    print(f"Saved model to {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Export trained PyTorch model to TorchScript format for deployment."
    )
    parser.add_argument(
        "--task",
        required=True,
        type=str,
        help="Name of the task (e.g., T1/BaseWalk). Config is loaded from envs/<task>.yaml"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path of model checkpoint to load. Overrides config file if provided. "
             "Use -1 to auto-find the latest checkpoint."
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Custom output path for the exported .pt file. "
             "Defaults to <checkpoint_stem>.pt"
    )
    args = parser.parse_args()

    # Load and validate config
    cfg = load_config(args.task)

    # Resolve checkpoint path
    checkpoint_path = resolve_checkpoint_path(cfg, args.task, args.checkpoint)

    # Export model
    export_model(checkpoint_path, cfg, args.output)


if __name__ == "__main__":
    main()