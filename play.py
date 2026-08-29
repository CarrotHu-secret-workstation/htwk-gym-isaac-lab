# Copyright (c) 2026 HTWK Gym -> Isaac Lab 2.3.0 migration.
# Thin launcher for backward compatibility (`python play.py ...`).
#
# The Isaac Lab (2.3.0) implementation now lives in `scripts/play.py`.
# The legacy Isaac Gym version is backed up under `legacy_isaacgym/play.py`.
"""Play a trained K1 ParameterWalk policy (delegates to scripts/play.py)."""
import os
import subprocess
import sys

if __name__ == "__main__":
    root = os.path.dirname(os.path.abspath(__file__))
    script = os.path.join(root, "scripts", "play.py")
    sys.exit(subprocess.call([sys.executable, script] + sys.argv[1:]))
