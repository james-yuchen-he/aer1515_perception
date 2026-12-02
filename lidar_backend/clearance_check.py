"""Entry point to the LiDAR backend: does one more load fit in a rack bay?

Inputs
    - Views (bay_cube.View), one per robot stop, all in one map frame: a LiDAR scan with its sensor origin and, if a
      camera image was taken with it, the camera's intrinsics and pose and a BayCubeQuery from the VLM front end
      picked in that image (the bay's four boundary masks: left / right upright, upper / lower beam or floor). Each
      scan is matched only to its own image's masks; scans without an image only feed the occupancy grid.
    - The loads to check.
Output
    - One CargoFitVerdict per load, keyed by CargoSpec.name.

Pipeline (one module per step)
    1. bay_cube.py   front plane: a vertical RANSAC plane through the LiDAR points on the beam masks.
    2. bay_cube.py   bay cube: the opening between the four boundaries, extruded into the shelf by the bay depth.
    3. occupancy.py  occupancy grid: top-down 2D grid of the cube, 1 cm cells, UNKNOWN / FREE / OCCUPIED, from the rays.
    4. fit_check.py  fit check: the load's height against the opening, then a search for a free footprint with the
                     NFPA 13 flue and upright clearances. Answers fits / does not fit / not sure.
Helpers: camera.py (LiDAR points <-> image masks), params.py (every tuning constant), scan_fusion.py (multi-scan
input: LidarScan, each scan at its true pose).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root, for interface/
from interface.interface import BayEvaluationResult, CargoSpec
from bay_cube import (BayCube, BayCubeBuilder, EdgeEstimates, FrontPlane, View, bay_cube, estimate_front_plane,
                      one_image_views)
from camera import camera_view, mask_shape, pixels_on_plane, points_in_mask, to_camera
from fit_check import fit_verdict, get_load_top_height, placements
from occupancy import occupancy_grid_2d
from params import (BAY_DEPTH_M, BEAM_END_MARGIN_M, CARGO_OVERHANG_M, FLUE_M, FREE, GRID_CELL_M, HEIGHT_TOL_M,
                    OCCUPIED, SUPPORT_CLEARANCE, TOP_CLEARANCE, UNKNOWN, UPRIGHT_GAP_M, UPRIGHT_PLANE_TOL)
from scan_fusion import LidarScan

# What callers reach as `clearance_check.<name>` (e.g. `import clearance_check as cc; cc.bay_cube(...)`).
__all__ = [
    "check_clearance", "View", "one_image_views",
    # Steps 1-2: front plane and bay cube.
    "estimate_front_plane", "FrontPlane", "bay_cube", "BayCubeBuilder", "BayCube", "EdgeEstimates",
    # Step 3: occupancy grid.
    "occupancy_grid_2d",
    # Step 4: fit check.
    "fit_verdict", "get_load_top_height", "placements",
    # LiDAR points <-> image masks.
    "camera_view", "mask_shape", "pixels_on_plane", "points_in_mask", "to_camera",
    # Input types and constants.
    "LidarScan", "CargoSpec",
    "BAY_DEPTH_M", "BEAM_END_MARGIN_M", "CARGO_OVERHANG_M", "FLUE_M", "GRID_CELL_M", "HEIGHT_TOL_M",
    "SUPPORT_CLEARANCE", "TOP_CLEARANCE", "UPRIGHT_GAP_M", "UPRIGHT_PLANE_TOL", "UNKNOWN", "FREE", "OCCUPIED",
]


def check_clearance(views: list[View], cargo: list[CargoSpec]) -> BayEvaluationResult:
    """Evaluate whether each load fits in the bay.

    Args:
        views: One per robot stop: a scan and, if taken with it, an image's camera and masks (see bay_cube.View).
               For a single image, one_image_views(scans, K, T_points_cam, query) builds them.
        cargo: The loads to check.

    Returns:
        One CargoFitVerdict per load, keyed by CargoSpec.name.

    Raises:
        ValueError: If the masks and LiDAR points do not give a bay cube (see estimate_front_plane, bay_cube).
    """
    # Steps 1-2: front plane, then the bay cube.
    plane = estimate_front_plane(views)
    cube = bay_cube(views, plane)

    # Steps 3-4: each load's own occupancy grid (the cube below the load's top), from every scan with or without an
    # image, then the fit check on it.
    scans = [view.scan for view in views]
    verdicts = {}
    for load in cargo:
        grid = occupancy_grid_2d(scans, cube, get_load_top_height(cube, load))
        verdicts[load.name], _ = fit_verdict(grid, cube, load)
    return verdicts
