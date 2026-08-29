# Copyright (c) 2026 HTWK Gym -> Isaac Lab 2.3.0 migration.
# Convert the K1 URDF into a USD asset usable by the ArticulationCfg.
#
# Usage (from the repo root, on the Isaac Lab / Isaac Sim host):
#   python scripts/convert_urdf_to_usd.py --merge-joints
#
# The generated USD is written next to the URDF:
#   resources/K1/K1_locomotion.usd   (matches K1_USD_PATH in envs/K1/k1_asset_cfg.py)
#
# Notes:
#   - `merge_fixed_joints=True` mirrors the legacy `collapse_fixed_joints: true`:
#     fixed links (head / arms / waist) collapse into their parents.
#   - The joint drive gains set here are generic; the per-task PD gains actually used
#     at runtime live in `envs/K1/k1_asset_cfg.py` (ImplicitActuatorCfg).
#   - Must run with an Isaac Sim python (isaaclab python), NOT the base python.
"""Utility to convert the K1 URDF into USD format (Isaac Lab 2.3.0)."""
import argparse
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Convert K1 URDF into a USD asset.")
parser.add_argument(
    "--input", type=str, default="resources/K1/K1_locomotion.urdf",
    help="Path to the input URDF file.",
)
parser.add_argument(
    "--output", type=str, default="resources/K1/K1_locomotion.usd",
    help="Path to the output USD file.",
)
parser.add_argument(
    "--merge-joints", action="store_true", default=True,
    help="Collapse links connected by fixed joints (mirrors collapse_fixed_joints).",
)
parser.add_argument("--fix-base", action="store_true", default=False, help="Fix the base link.")
parser.add_argument("--joint-stiffness", type=float, default=100.0, help="Default joint drive stiffness.")
parser.add_argument("--joint-damping", type=float, default=1.0, help="Default joint drive damping.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# launch the Omniverse / Isaac Sim app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg  # noqa: E402
from isaaclab.utils.assets import check_file_path  # noqa: E402
from isaaclab.utils.dict import print_dict  # noqa: E402


def main():
    urdf_path = os.path.abspath(args_cli.input)
    if not check_file_path(urdf_path):
        raise ValueError(f"Invalid file path: {urdf_path}")

    dest_path = os.path.abspath(args_cli.output)
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)

    urdf_converter_cfg = UrdfConverterCfg(
        asset_path=urdf_path,
        usd_dir=os.path.dirname(dest_path),
        usd_file_name=os.path.basename(dest_path),
        fix_base=args_cli.fix_base,
        merge_fixed_joints=args_cli.merge_joints,
        # legacy `self_collisions: 0` = self-collisions ENABLED (1 disables). Isaac Lab 2.3
        # has no ArticulationCfg.collision field, so this must be set at conversion time.
        self_collision=True,
        force_usd_conversion=True,
        joint_drive=UrdfConverterCfg.JointDriveCfg(
            gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                stiffness=args_cli.joint_stiffness,
                damping=args_cli.joint_damping,
            ),
            target_type="position",
        ),
    )

    print("-" * 80)
    print(f"Input URDF file : {urdf_path}")
    print("URDF importer config:")
    print_dict(urdf_converter_cfg.to_dict(), nesting=0)
    print("-" * 80)

    urdf_converter = UrdfConverter(urdf_converter_cfg)
    print("URDF importer output:")
    print(f"Generated USD file: {urdf_converter.usd_path}")
    print("-" * 80)


if __name__ == "__main__":
    main()
    simulation_app.close()
