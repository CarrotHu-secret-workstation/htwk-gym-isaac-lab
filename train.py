# Copyright (c) 2026 HTWK Gym -> Isaac Lab 2.3.0 migration.
# Thin launcher for backward compatibility (`python train.py ...`).
#
# The Isaac Lab (2.3.0) implementation now lives in `scripts/train.py`.
# The legacy Isaac Gym version is backed up under `legacy_isaacgym/train.py`.
"""Train the K1 ParameterWalk agent (delegates to scripts/train.py)."""
import os
import subprocess
import sys

if __name__ == "__main__":
    root = os.path.dirname(os.path.abspath(__file__))
    script = os.path.join(root, "scripts", "train.py")
    sys.exit(subprocess.call([sys.executable, script] + sys.argv[1:]))
