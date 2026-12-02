"""Step 4 of the clearance check: does one more load fit in the bay?

Height: the load stands on the lower bound and must stay under the upper bound. Footprint: every grid cell is tried
as the load's front-left corner (placements); the footprint must be free, with NFPA 13 clearances: FLUE_M to the next
load along the beam, UPRIGHT_GAP_M to the uprights. The search runs twice, with UNKNOWN cells taken as occupied
(pessimistic) and as free (optimistic):
    a pessimistic placement exists   -> fits (sure)
    no optimistic placement exists   -> does not fit (sure)
    otherwise                        -> not sure: the answer hinges on UNKNOWN cells
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root, for interface/
from interface.interface import CargoFitVerdict, CargoSpec
from bay_cube import BayCube
from params import (FLUE_M, FREE, GRID_CELL_M, HEIGHT_TOL_M, LIFT_CLEARANCE_M, OCCUPIED, SUPPORT_CLEARANCE,
                    TOP_CLEARANCE, UPRIGHT_GAP_M)


def _n_cells(length_m: float) -> int:
    """Grid cells needed to cover a length (rounded up)."""
    return int(np.ceil(length_m / GRID_CELL_M - 1e-9))


def placements(free: np.ndarray, width_m: float, depth_m: float, optimistic: bool = False) -> np.ndarray:
    """Every grid cell tried as the front-left corner of the new load's footprint.

    Cell (i, j) is a valid placement if the footprint, n_width x n_depth cells from (i, j) towards +x (right) and +y
    (into the shelf), lies inside the grid and
        - leaves UPRIGHT_GAP_M to each upright: the grid's x ends are the uprights' inner faces, so the footprint
          stays out of the outer UPRIGHT_GAP_M of the grid;
        - is free, together with a FLUE_M flue zone on its left and right (over the footprint's depth): no other load
          within FLUE_M. The flue zones are clipped to the same inner part of the grid: the strips next to the
          uprights only need UPRIGHT_GAP_M, and they hold the uprights' own stray points.
    Each test is O(1) with a summed-area table of the not-free cells.

    Cell quantization: sizes are rounded up to whole cells, so a placement found guarantees the footprint and its
    flue zones fit between the cells that hold points. With `optimistic`, the run of free cells across the beam may
    be 2 cells shorter: the points bounding it may sit anywhere in their cells, so the true gap can be up to 2 cells
    longer than its free cells; no placement then rules the fit out.

    Args:
        free:       (nx, ny) bool, cells taken as free.
        width_m:    load width along the beam (bay x).
        depth_m:    load depth into the shelf (bay y).
        optimistic: give the quantization the benefit of the doubt (see above).

    Returns:
        (nx, ny) bool, True where the load's front-left corner can go.
    """
    nx, ny = free.shape
    n_width, n_depth = _n_cells(width_m), _n_cells(depth_m)
    if optimistic:
        n_width = max(n_width - 2, 1)
    n_flue, n_gap = _n_cells(FLUE_M), _n_cells(UPRIGHT_GAP_M)

    # Summed-area table: sat[a, b] is the number of not-free cells in [0, a) x [0, b).
    sat = np.zeros((nx + 1, ny + 1), np.int64)
    sat[1:, 1:] = (~free).cumsum(0).cumsum(1)

    i = np.arange(nx)[:, None]
    j = np.arange(ny)[None, :]
    # Cells that must be free: in x the footprint plus its flue zones, in y the footprint.
    x0 = np.clip(i - n_flue, n_gap, nx - n_gap)
    x1 = np.clip(i + n_width + n_flue, n_gap, nx - n_gap)
    y0, y1 = j, np.minimum(j + n_depth, ny)
    n_blocked = sat[x1, y1] - sat[x0, y1] - sat[x1, y0] + sat[x0, y0]

    inside = (i >= n_gap) & (i + n_width <= nx - n_gap) & (j + n_depth <= ny)
    return inside & (n_blocked == 0)


def get_load_top_height(cube: BayCube, cargo: CargoSpec) -> float:
    """Bay z up to which the footprint of `cargo` must be clear: its top, standing on the lower bound, plus
    LIFT_CLEARANCE_M. Pass it to occupancy_grid_2d for that cargo's grid."""
    return float(cube.lo[2] - SUPPORT_CLEARANCE + cargo.height_m + LIFT_CLEARANCE_M)


def fit_verdict(grid: np.ndarray, cube: BayCube, cargo: CargoSpec) -> tuple[CargoFitVerdict, dict]:
    """Does one more `cargo` fit in the bay cube?

    Args:
        grid:  Occupancy grid made for this cargo's height: occupancy_grid_2d(scans, cube, get_load_top_height(cube, cargo)).
        cube:  Bay cube.
        cargo: The load.

    Returns:
        The verdict, and details: the opening's height, the number of pessimistic / optimistic placements and one of
        each (bay-frame x, y of the footprint's front-left corner), or None. A height within HEIGHT_TOL_M of the
        opening is not sure.
    """
    room = (cube.hi[2] + TOP_CLEARANCE) - (cube.lo[2] - SUPPORT_CLEARANCE)
    sure_ok = placements(grid == FREE, cargo.width_m, cargo.depth_m)
    maybe_ok = placements(grid != OCCUPIED, cargo.width_m, cargo.depth_m, optimistic=True)

    def first_corner(ok: np.ndarray):
        if not ok.any():
            return None
        i, j = np.argwhere(ok)[0]
        return [float(cube.lo[0] + i * GRID_CELL_M), float(cube.lo[1] + j * GRID_CELL_M)]

    info = {"height_room_m": float(room), "n_sure": int(sure_ok.sum()), "n_maybe": int(maybe_ok.sum()),
            "sure_corner": first_corner(sure_ok), "maybe_corner": first_corner(maybe_ok)}
    if cargo.height_m <= room - HEIGHT_TOL_M and sure_ok.any():
        return CargoFitVerdict(is_sure=True, fits_additional=True), info
    if cargo.height_m > room + HEIGHT_TOL_M or not maybe_ok.any():
        return CargoFitVerdict(is_sure=True, fits_additional=False), info
    return CargoFitVerdict(is_sure=False, fits_additional=False), info
