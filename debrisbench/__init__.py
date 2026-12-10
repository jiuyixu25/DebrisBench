"""DebrisBench: evaluating and improving robotic grasping and sorting of construction and demolition waste."""

import os
import sys

__version__ = "1.0.0"

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")  # off-screen rendering of the depth images. Use "osmesa" on a machine without a GPU.
