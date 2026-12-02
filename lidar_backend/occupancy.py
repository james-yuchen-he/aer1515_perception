"""Step 3 of the clearance check: a deterministic top-down 2D occupancy grid of the bay cube.

Cell [i, j] covers bay x in lo_x + [i, i + 1) * GRID_CELL_M and bay y in lo_y + [j, j + 1) * GRID_CELL_M.

    1. Start with every cell UNKNOWN.
    2. Keep the points whose bay z lies in the cube's height range (up to z_top), and project them onto the XY plane.
    3. The cell each kept point falls in becomes OCCUPIED.
    4. Ray-cast in 2D from the scan's sensor origin (projected onto the XY plane too) to each kept point: the cells
       the ray crosses become FREE, up to the first OCCUPIED cell, which blocks it. So the space behind an object
       stays UNKNOWN.
    5. Fill between neighbouring rays. The LiDAR fires at fixed horizontal directions, and every ring fired in one
       direction projects onto the same 2D line, so the rays of step 4 are lines a few cm apart with UNKNOWN cells in
       between. Sort a scan's rays by direction; two neighbours at most WEDGE_MAX_DEG apart bound a wedge, and its
       UNKNOWN cells (by centre) become FREE up to the shorter of the two rays' free lengths, stopped early by any
       OCCUPIED cell inside the wedge. A wider gap (no return, or the points there are outside the z range) is left
       UNKNOWN.
Every point (all scans) is marked before any ray is cast, so the result does not depend on the order of the scans
or points.
"""
import numpy as np

from bay_cube import BayCube
from params import FREE, GRID_CELL_M, OCCUPIED, RAY_BATCH, RAY_STEP_M, UNKNOWN, WEDGE_MAX_DEG
from scan_fusion import LidarScan


def grid_shape(cube: BayCube) -> np.ndarray:
    """(nx, ny) cells of the cube's top-down grid."""
    return np.ceil((cube.hi[:2] - cube.lo[:2]) / GRID_CELL_M).astype(int)


def to_cells(xy: np.ndarray, cube: BayCube, shape: np.ndarray) -> np.ndarray:
    """(N, 2) bay-frame x, y -> (M, 2) grid indices of the ones that fall inside the grid."""
    ij = np.floor((xy - cube.lo[:2]) / GRID_CELL_M).astype(int)
    return ij[((ij >= 0) & (ij < shape)).all(1)]


def clip_to_box(o: np.ndarray, p: np.ndarray, lo: np.ndarray, hi: np.ndarray):
    """Part of each 2D segment o + t (p - o), t in [0, 1], inside the box [lo, hi] (slab test).

    Returns (t_in, t_out) per segment; the segment crosses the box iff t_in <= t_out.
    """
    d = p - o
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (lo - o) / d, (hi - o) / d
    parallel = d == 0
    inside = (o >= lo) & (o <= hi)
    t_near = np.where(parallel, np.where(inside, -np.inf, np.inf), np.minimum(t1, t2))
    t_far = np.where(parallel, np.where(inside, np.inf, -np.inf), np.maximum(t1, t2))
    return np.maximum(t_near.max(1), 0.0), np.minimum(t_far.min(1), 1.0)


def cast_rays(grid: np.ndarray, o: np.ndarray, ends: np.ndarray, cube: BayCube, occupied: np.ndarray) -> np.ndarray:
    """Mark FREE the cells the 2D rays o -> ends cross before their first OCCUPIED cell (sampled every RAY_STEP_M).

    Returns:
        (N,) each ray's free length from o, in m: up to its first OCCUPIED sample, or its whole length if it meets
        none inside the grid.
    """
    shape = np.array(grid.shape)
    d = ends - o
    free_len = np.linalg.norm(d, axis=1)
    t_in, t_out = clip_to_box(o, ends, cube.lo[:2], cube.lo[:2] + shape * GRID_CELL_M)
    crossing = np.flatnonzero(t_in <= t_out)
    n = np.ceil(free_len[crossing] * (t_out - t_in)[crossing] / RAY_STEP_M).astype(int) + 1  # samples per ray

    for s in range(0, len(crossing), RAY_BATCH):
        rays, nb = crossing[s:s + RAY_BATCH], n[s:s + RAY_BATCH]
        ray = np.repeat(np.arange(len(nb)), nb)                         # which ray (of this batch) each sample is on
        k = np.arange(len(ray)) - np.repeat(np.cumsum(nb) - nb, nb)     # sample number along its ray
        t0, t1 = t_in[rays][ray], t_out[rays][ray]
        t = t0 + (t1 - t0) * k / np.maximum(nb[ray] - 1, 1)
        ij = np.clip(np.floor((o + t[:, None] * d[rays][ray] - cube.lo[:2]) / GRID_CELL_M).astype(int),
                     0, shape - 1)  # inside the grid by the clipping; clip only guards rounding

        # The ray stops at its first sample in an OCCUPIED cell.
        first_hit = nb.copy()
        hit = occupied[ij[:, 0], ij[:, 1]]
        np.minimum.at(first_hit, ray[hit], k[hit])
        free = k < first_hit[ray]
        grid[ij[free, 0], ij[free, 1]] = FREE

        blocked = first_hit < nb
        tb = t_in[rays] + (t_out - t_in)[rays] * first_hit / np.maximum(nb - 1, 1)
        free_len[rays[blocked]] = (tb * free_len[rays])[blocked]
    return free_len


def fill_wedges(grid: np.ndarray, o: np.ndarray, ends: np.ndarray, free_len: np.ndarray, cube: BayCube,
                occupied: np.ndarray) -> None:
    """Mark FREE the UNKNOWN cells between neighbouring rays of one scan (step 5 of the module docstring)."""
    order = np.argsort(np.arctan2(ends[:, 1] - o[1], ends[:, 0] - o[0]), kind="stable")
    az = np.arctan2(ends[order, 1] - o[1], ends[order, 0] - o[0])  # (N,) ray directions, ascending
    if len(az) < 2:
        return
    # Wedge w lies between rays w and w + 1.
    reach = np.minimum(free_len[order][:-1], free_len[order][1:])
    reach[np.diff(az) > np.radians(WEDGE_MAX_DEG)] = 0.0

    # Each cell's centre: which wedge it is in and how far from the sensor.
    ii, jj = np.meshgrid(np.arange(grid.shape[0]), np.arange(grid.shape[1]), indexing="ij")
    c = cube.lo[:2] + (np.stack([ii, jj], -1) + 0.5) * GRID_CELL_M - o
    w = np.searchsorted(az, np.arctan2(c[..., 1], c[..., 0]), side="right") - 1
    r = np.linalg.norm(c, axis=-1)
    inside = (w >= 0) & (w < len(reach))

    # An OCCUPIED cell inside a wedge stops it there.
    hit = inside & occupied
    np.minimum.at(reach, w[hit], r[hit])

    free = inside & (grid == UNKNOWN)
    free[free] = r[free] < reach[w[free]]
    grid[free] = FREE


def occupancy_grid_2d(scans: list[LidarScan], cube: BayCube, z_top: float | None = None) -> np.ndarray:
    """Top-down occupancy grid of the bay cube from the scans' points and rays.

    Args:
        scans: LiDAR scans (map frame), each with its sensor origin.
        cube:  Bay cube; the grid covers its x, y extent.
        z_top: Only points with bay z in [cube.lo z, z_top] are used (default: the cube's top). For a load's grid, pass
               get_load_top_height(cube, load), so e.g. a sign hanging above the load is ignored.

    Returns:
        (nx, ny) int8 grid of UNKNOWN / FREE / OCCUPIED.
    """
    z_top = cube.hi[2] if z_top is None else min(z_top, cube.hi[2])
    shape = grid_shape(cube)
    grid = np.full(shape, UNKNOWN, np.int8)

    rays = []  # per scan: (sensor origin x, y; kept points' x, y), all in the bay frame
    for scan in scans:
        b = cube.to_bay(scan.points)
        b = b[(b[:, 2] >= cube.lo[2]) & (b[:, 2] <= z_top)]
        rays.append((cube.to_bay(scan.origin[None])[0, :2], b[:, :2]))

    for _, xy in rays:
        ij = to_cells(xy, cube, shape)
        grid[ij[:, 0], ij[:, 1]] = OCCUPIED

    occupied = grid == OCCUPIED
    for o, xy in rays:
        free_len = cast_rays(grid, o, xy, cube, occupied)
        fill_wedges(grid, o, xy, free_len, cube, occupied)
    return grid
