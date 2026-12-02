"""Multi-scan LiDAR input for the backend: every scan in one map frame, with its own sensor origin.

The robot stops at several poses and takes one LiDAR scan at each. The backend needs every scan in the same frame
*with its own sensor origin*, because free space is measured by tracing each ray from the sensor that cast it; merging
the clouds into one would lose that. The scans are placed at the robot's true poses (scene.json in the datasets, the
simulator in teleop_rack.py): there is no odometry error and no registration (decided 2026-12-01; the planar ICP and
the odometry-noise experiments are in git history, commit 3e026d92).
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class LidarScan:
    """One LiDAR scan in the map frame."""
    points: np.ndarray      # (N, 3) returns
    origin: np.ndarray      # (3,) sensor position (every ray starts here)


def apply(T: np.ndarray, p: np.ndarray) -> np.ndarray:
    """(N, 3) points transformed by the (4, 4) pose T."""
    return p @ T[:3, :3].T + T[:3, 3]
