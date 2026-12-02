"""Entry point to the LiDAR backend: bay clearance check.

Inputs
    - LiDAR scans in one map frame, each with its own sensor origin (scan_fusion.LidarScan): one scan taken with the
      image, or several taken while the robot drives across the bay (a local map), and the RGB image.
    - A BayCubeQuery from the VLM front end: the bay's front-face boundary masks and the list of target cargo to check for clearance.

Output
    - One CargoFitVerdict per target cargo (see interface/interface.py), keyed by CargoSpec.name.

Pipeline
    1. Front plane: RANSAC fit of the bay's front plane, starting from the beams (a floor lower bound is not used).
       The plane is constrained to be vertical (rack faces are plumb): only its yaw about the vertical and its
       offset are estimated, so a tilt can not lean the bay frame.
       The beam points are the camera-visible LiDAR points that project onto the beam masks, kept only up to the
       FRONT_DEPTH_PERCENTILE-th percentile of their camera depth: the farthest ones are on the back of the shelf
       (the rear beam, seen through the gap under the decking).
       The front end must identify at least one of the upper or lower beam:
         - both present: use both beams to estimate the front plane.
         - one present:  use that beam alone (fine with the vertical constraint: a thin beam only had trouble
                         constraining the tilt, which is now fixed).
    2. Bay cube: bound the front plane with the boundaries to get the bay's 2D opening, then extrude it into the
       shelf by the known bay depth (plus a front overhang allowance, since loads stick out past the front beam).
         - left / right:  inner edges of the uprights, from the LiDAR points on the upright masks.
         - lower / upper: top of the lower beam / underside of the upper beam, ignoring BEAM_END_MARGIN_M next to
                          each upright (the beam's end connectors). From the LiDAR points on the beam mask, depth-
                          filtered to BEAM_DEPTH_BAND_M behind the front plane (the rear beam, ~0.9 m back, is dropped),
                          when a scan's sensor sees that surface (below an underside / above a top, by
                          SENSOR_VIEW_MARGIN_M); otherwise from the beam-mask pixels cast onto the front plane (LiDAR
                          would then only see the beam's face, whose edge it resolves to a ring spacing only, ~5 cm).
                          The cube stops TOP_CLEARANCE below the upper bound. A floor lower bound (is_floor) gives the height of the floor plane fitted
                          to the LiDAR points on the floor mask, at the opening's front. A missing lower bound means
                          the foot of the uprights; a missing upper beam means the top of the uprights.
    3. Occupancy grid: top-down grid of the cube on the ground plane, at 1 cm resolution, UNKNOWN / FREE / OCCUPIED,
       from every scan's rays. Two variants:
         - occupancy_grid_2d: project first. Cells with a point become OCCUPIED; a ray that leaves the cube without
           passing over an OCCUPIED cell makes every cell on its path FREE.
         - occupancy_grid_3d (used): trace first, in voxels, then project. A cell is OCCUPIED if a point projects
           into it, FREE only if every voxel of the column above it was crossed by a ray and holds no point,
           UNKNOWN otherwise. Projecting first lets one ray that passes over a load (or through a pallet's fork
           pocket) mark the load's whole column FREE; tracing first does not.
    4. Fit check, per target cargo (fit_verdict), on the grid of the cube's part below the cargo's top
       (+ LIFT_CLEARANCE_M; load_top): the height against the opening, then every grid cell as the
       front-left corner of the cargo's footprint (placements), which must be free with NFPA 13 clearances: FLUE_M
       to the next load along the beam, UPRIGHT_GAP_M to the uprights. Run once with only FREE cells as free and
       once with UNKNOWN also free: it fits (sure) if the first finds a placement, does not fit (sure) if the second
       finds none, and is not sure otherwise.

Points from every scan are matched to the image masks only where the camera could see them (a z-buffer test): scans
from other poses see behind the uprights and beams, and those points would otherwise land on the masks.

Assumes the points' frame is gravity aligned (z up), as is the world frame of the scenes.
"""
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.ndimage import minimum_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, for interface/
from interface.interface import BayCubeQuery, BayEvaluationResult, CargoFitVerdict, CargoSpec, FrontBoundaryMask
from scan_fusion import LidarScan
from surface_ransac import MIN_SEED_POINTS, PLANE_TOL, ransac_plane, to_camera

BAY_DEPTH_M = 1.0668        # m: prior bay depth, front face to back face (42" upright frames)
CARGO_OVERHANG_M = 0.10     # m: prior on how far loads may stick out in front of the front beam (pallets overhang it
                            # by ~3"; 5-7 cm in the scenes). The cube starts this far in front of the front plane
CARGO_REAR_OVERHANG_M = 3 * 0.0254  # m: loads may also stick out this far behind the back of the bay (a 48" deep
                                    # pallet on 42" frames overhangs 3" front and back). The cube ends this far
                                    # behind BAY_DEPTH_M
FLUE_M = 6 * 0.0254         # m: NFPA 13 transverse flue: a load must be at least this far from the next load along
                            # the beam
UPRIGHT_GAP_M = 3 * 0.0254  # m: a load must be at least this far from an upright
LIFT_CLEARANCE_M = 0.05     # m: room kept above a load's top in its footprint check (lifted on the forks while it
                            # goes in): only points / free space below its top + this count (load_top)
HEIGHT_TOL_M = 0.01         # m: a cargo height within this of the measured opening height is too close to call
                            # (the beam edges are good to ~0.25" = 0.6 cm)
FRONT_DEPTH_PERCENTILE = 99.0   # %: beam points deeper (camera depth) than this percentile of the beam points are
                                # dropped before the front-plane fit: they lie on the back of the shelf
EDGE_PERCENTILE = 1.0       # %: boundary edges are robust extremes; ignore this share of stray mask pixels / points
BEAM_DEPTH_BAND_M = (-0.03, 0.15)   # m: beam points used for the top / bottom edges lie this far behind the front
                                    # plane (y): the front beam's face (y ~ 0) and its underside / top (y up to its
                                    # depth); the rear beam of the same level (~0.9 m back) and the decking are dropped
BEAM_END_MARGIN_M = 0.05    # m: beam points / pixels this close to an upright's inner edge are ignored for the top /
                            # bottom edges: the beam's end connector plates reach several cm past the beam there
SENSOR_VIEW_MARGIN_M = 0.10 # m: a scan's LiDAR sees a beam's underside (top) if its sensor is at least this far below
                            # (above) it; otherwise the beam's edge comes from the mask pixels
UPRIGHT_PLANE_TOL = 0.08    # m: upright points this close to the front plane are on the front post (its front and
                            # inner side faces); farther ones are seen through the post's holes or past it
SUPPORT_CLEARANCE = 0.05    # m: the cube starts this far above the lower bound, so the decking / floor the cargo
                            # stands on is not counted as occupancy (5x the 1 cm LiDAR noise)
TOP_CLEARANCE = 0.02        # m: the cube stops this far below the upper bound, so the LiDAR returns on the beam's
                            # underside (1 cm noise) are not counted as occupancy
VISIBLE_RADIUS_PX = 3       # px: z-buffer neighbourhood for the camera-visibility test
VISIBLE_BAND = 0.10         # m: a point is visible to the camera if within this depth of the nearest point around it
GRID_CELL_M = 0.01          # m: occupancy grid resolution
FREE_VOXEL_M = (0.05, 0.05, 0.08)   # m: free-space voxel (x, y, z) for occupancy_grid_3d, about the ray spacing
                                    # (5 cm voxels: 58% of the free space seen; 8 cm tall: 75%, still 98% precise)
FLOOR_REGION_M = 1.5        # m: floor points used for the floor plane: this far around the opening, in front of it and
                            # under it (local floor; falls back to every floor point if too few)
FLOOR_MAX_TILT_DEG = 10.0   # a floor plane tilted more than this from horizontal is rejected (mask on something else)
FREE_STOP_M = 0.03          # m: a ray frees voxels only up to this distance before its return (3x the LiDAR noise)
RAY_STEP_M = GRID_CELL_M / 4    # m: sampling step along a ray (skips only cells it clips at a corner)
FREE_RAY_STEP_M = 0.01      # m: sampling step along a ray through the free-space voxels
RAY_CHUNK = 2_000_000       # ray samples traced per batch, to bound memory
UNKNOWN, FREE, OCCUPIED = -1, 0, 1


def camera_view(points: np.ndarray, K: np.ndarray, T_points_cam: np.ndarray, shape: tuple[int, int]):
    """Project the points into the image and flag the ones the camera can see.

    Visibility is a z-buffer test on the points themselves: a point is visible if no other point within
    VISIBLE_RADIUS_PX pixels is more than VISIBLE_BAND nearer the camera.

    Returns:
        uv:      (N, 2) pixel coordinates.
        depth:   (N,) depth along the camera axis, in meters.
        visible: (N,) True for points in front of the camera, inside the image and not hidden behind other points.
    """
    H, W = shape
    uv, depth = to_camera(T_points_cam, K, points)
    u, v = np.floor(uv[:, 0]).astype(int), np.floor(uv[:, 1]).astype(int)
    inside = (depth > 0.1) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    zbuf = np.full((H, W), np.inf)
    np.minimum.at(zbuf, (v[inside], u[inside]), depth[inside])
    near = minimum_filter(zbuf, size=2 * VISIBLE_RADIUS_PX + 1, mode="constant", cval=np.inf)
    visible = inside.copy()
    visible[inside] = depth[inside] <= near[v[inside], u[inside]] + VISIBLE_BAND
    return uv, depth, visible


def points_in_mask(mask: FrontBoundaryMask, uv: np.ndarray, visible: np.ndarray) -> np.ndarray:
    """Return the indices of the camera-visible points whose image projection lands on the mask.

    Args:
        mask:    Boundary mask. `masks_2d` may be a single (H, W) mask or a stack (N, H, W), in which case their union
                 is used.
        uv:      (N, 2) pixel coordinates of the points.
        visible: (N,) camera visibility of the points (see camera_view).

    Returns:
        (M,) indices into `uv` of visible points on the mask.
    """
    m = np.asarray(mask.masks_2d, bool)
    if m.ndim == 3:
        m = m.any(0)
    idx = np.where(visible)[0]
    return idx[m[np.floor(uv[idx, 1]).astype(int), np.floor(uv[idx, 0]).astype(int)]]


def mask_shape(query: BayCubeQuery) -> tuple[int, int]:
    return np.asarray(query.left_upright.masks_2d).shape[-2:]


def ransac_vertical_plane(P: np.ndarray, iters: int = 300, tol: float = PLANE_TOL, seed: int = 0):
    """Fit a vertical plane n.x + off = 0 (n_z = 0) to P: a RANSAC line fit in the top view.

    Each hypothesis is the vertical plane through 2 random points (their horizontal separation must be >= tol);
    the one with the most points within `tol` wins. Only yaw and offset are free, so the plane can not tilt.

    Returns:
        n (3,) horizontal unit normal, off, inlier count.
    """
    rng = np.random.default_rng(seed)
    best_n, best_off, best_count = None, None, -1
    for _ in range(iters):
        a, b = P[rng.choice(len(P), 2, replace=False)]
        d = b[:2] - a[:2]
        if np.linalg.norm(d) < tol:                        # (almost) the same column: no direction
            continue
        n = np.array([-d[1], d[0], 0.0]) / np.linalg.norm(d)
        off = -n @ a
        count = int((np.abs(P @ n + off) < tol).sum())
        if count > best_count:
            best_n, best_off, best_count = n, off, count
    if best_n is None:
        raise ValueError("the beam points span no horizontal extent: no vertical plane through them")
    return best_n, best_off, best_count


def estimate_front_plane(points: np.ndarray, K: np.ndarray, T_points_cam: np.ndarray, query: BayCubeQuery):
    """
    Step 1: estimate the bay's front plane n.x + off = 0 from the beam masks.
    
    Projects the LiDAR points into the image, keeps the camera-visible ones that
    land on the upper and/or lower beam masks, drops those deeper (camera depth)
    than the FRONT_DEPTH_PERCENTILE-th percentile of them (the back of the
    shelf), and fits a vertical RANSAC plane through the rest
    (ransac_vertical_plane: yaw and offset only).

    Args:
        points:       (N, 3) LiDAR points of all scans, in the map frame.
        K:            (3, 3) camera intrinsics.
        T_points_cam: (4, 4) camera pose in the map frame.
        query:        Front-end query; at least one of `upper_bound` / `lower_bound` must be a beam.

    Returns:
        n:             (3,) horizontal unit normal (n_z = 0), oriented towards the camera.
        off:           Plane offset.
        inlier_count:  Number of beam points within tolerance of the plane.
        beam_idx:      (M,) indices into `points` of the beam points used for the fit (after the depth filter).

    Raises:
        ValueError: If no beam mask is given, or too few LiDAR points land on the beam masks.
    """
    beams = [b for b in (query.upper_bound, query.lower_bound) if b is not None and not b.is_floor]
    if not beams:
        raise ValueError("the front end must identify at least one of the upper or lower beam (the floor does not "
                         "give the front plane)")

    uv, depth, visible = camera_view(points, K, T_points_cam, mask_shape(query))
    beam_idx = np.unique(np.concatenate([points_in_mask(b, uv, visible) for b in beams]))
    if len(beam_idx):
        beam_idx = beam_idx[depth[beam_idx] <= np.percentile(depth[beam_idx], FRONT_DEPTH_PERCENTILE)]
    if len(beam_idx) < MIN_SEED_POINTS:
        raise ValueError(f"only {len(beam_idx)} LiDAR points on the beam mask(s) -> not enough LiDAR support")

    n, off, count = ransac_vertical_plane(points[beam_idx])
    if n @ T_points_cam[:3, 3] + off < 0:                   # orient the normal towards the camera
        n, off = -n, -off
    return n, off, count, beam_idx


@dataclass
class BayCube:
    """The bay's free volume, as an axis-aligned box in the bay frame.

    Bay frame axes (unit vectors in the points' frame):
        x: along the front plane, horizontal, left to right as seen from the camera.
        z: up, along gravity (the front plane is vertical, so gravity lies in it).
        y: into the shelf, the front-plane normal pointing away from the camera; y = 0 on the front plane.
    `lo` / `hi` are the (x, y, z) bounds of the cube in that frame, in meters.
    """
    x_axis: np.ndarray
    y_axis: np.ndarray
    z_axis: np.ndarray
    plane_off: float          # y = y_axis . p + plane_off
    lo: np.ndarray
    hi: np.ndarray
    edge_source: dict = field(default_factory=dict)   # per edge: "lidar", "pixels", "floor" or "uprights"

    def to_bay(self, p: np.ndarray) -> np.ndarray:
        """(N, 3) points in the points' frame -> (N, 3) bay-frame coordinates (x, y, z)."""
        return np.stack([p @ self.x_axis, p @ self.y_axis + self.plane_off, p @ self.z_axis], -1)


def pixels_on_plane(mask: np.ndarray, K: np.ndarray, T_points_cam: np.ndarray, n: np.ndarray, off: float) -> np.ndarray:
    """Cast every mask pixel's camera ray onto the plane n.x + off = 0.

    Args:
        mask:         (H, W) or (N, H, W) boolean mask (a stack is merged).
        K:            (3, 3) camera intrinsics.
        T_points_cam: (4, 4) camera pose expressed in the points' frame.
        n, off:       Plane.

    Returns:
        (M, 3) intersection points in the points' frame, for the pixels whose ray meets the plane in front of
        the camera.
    """
    m = np.asarray(mask, bool)
    if m.ndim == 3:
        m = m.any(0)
    v, u = np.nonzero(m)
    rays = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0], (v + 0.5 - K[1, 2]) / K[1, 1], np.ones(len(u))], -1)
    rays = rays @ T_points_cam[:3, :3].T
    c = T_points_cam[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = -(n @ c + off) / (rays @ n)
    ok = np.isfinite(t) & (t > 0)
    return c + t[ok, None] * rays[ok]


def floor_height(points: np.ndarray, uv: np.ndarray, visible: np.ndarray, mask: FrontBoundaryMask, cube: BayCube,
                 x_lo: float, x_hi: float) -> float:
    """Bay-frame z of the floor at the front of the opening, from a RANSAC plane through the LiDAR points on the floor
    mask (local points around the opening first, all of them if too few).

    Raises:
        ValueError: If too few LiDAR points land on the floor mask, or their plane is not horizontal.
    """
    idx = points_in_mask(mask, uv, visible)
    b = cube.to_bay(points[idx])
    near = ((b[:, 0] > x_lo - FLOOR_REGION_M) & (b[:, 0] < x_hi + FLOOR_REGION_M)
            & (b[:, 1] > -FLOOR_REGION_M) & (b[:, 1] < BAY_DEPTH_M))
    P = points[idx[near]] if near.sum() >= MIN_SEED_POINTS else points[idx]
    if len(P) < MIN_SEED_POINTS:
        raise ValueError(f"only {len(P)} LiDAR points on the floor mask -> not enough LiDAR support")
    n_f, off_f, _ = ransac_plane(P)
    if n_f @ cube.z_axis < np.cos(np.radians(FLOOR_MAX_TILT_DEG)):
        raise ValueError(f"the floor-mask points do not form a horizontal plane "
                         f"(tilt {np.degrees(np.arccos(np.clip(n_f @ cube.z_axis, -1, 1))):.1f} deg)")
    base = (x_lo + x_hi) / 2 * cube.x_axis - cube.plane_off * cube.y_axis    # bay (x_mid, 0, 0)
    return float(-(n_f @ base + off_f) / (n_f @ cube.z_axis))


def bay_cube(points: np.ndarray, K: np.ndarray, T_points_cam: np.ndarray, query: BayCubeQuery,
             n: np.ndarray, off: float, origins: np.ndarray) -> BayCube:
    """Step 2: bound the front plane with the bay's boundaries and extrude the opening into the shelf.

    The left / right edges come from the LiDAR points on the upright masks that lie on the front post: LiDAR is
    dense horizontally, and its 3D points put the post's visible inner side face at the true edge (mask pixels cast
    onto the front plane would shift it inwards on oblique views). The lower / upper edges use the beam mask between
    the uprights, less BEAM_END_MARGIN_M at each end (the end connectors), from one of two sources:
        LiDAR points, depth-filtered to BEAM_DEPTH_BAND_M behind the front plane, if a scan's sensor sees the edge's
            surface (the underside of an upper beam from below, the top of a lower beam from above): those points lie
            on the edge itself. Mask pixels have no depth, so rear-beam pixels seen under the decking would, cast
            onto the front plane, land far below the front beam.
        mask pixels cast onto the front plane otherwise: the LiDAR then sees only the beam's face, and its rings
            (~5 cm apart) leave the edge up to a ring spacing off, too far into the opening. The camera is then near
            the beam's height or on its far side, where cast rear-beam pixels move little or away from the edge.
    A floor lower bound comes from the LiDAR points on the
    floor mask instead (floor_height): the floor is a large plane the LiDAR samples densely, and casting floor
    pixels onto the vertical front plane would not give its height.

    Args:
        points:       (N, 3) LiDAR points of all scans, in the map frame.
        K:            (3, 3) camera intrinsics.
        T_points_cam: (4, 4) camera pose in the map frame.
        query:        Front-end query.
        n, off:       Front plane from step 1, normal oriented towards the camera.
        origins:      (M, 3) sensor positions of the scans, in the map frame (which surfaces the LiDAR can see).

    Returns:
        The bay cube: the opening between the uprights and from SUPPORT_CLEARANCE above the lower bound up to
        TOP_CLEARANCE below the upper bound; from CARGO_OVERHANG_M in front of the front plane to
        BAY_DEPTH_M + CARGO_REAR_OVERHANG_M behind it. `edge_source` records where each edge came from.

    Raises:
        ValueError: If an upright has no LiDAR points on its front post, the uprights do not enclose an opening,
            a beam mask does not span the opening, the floor mask gives no horizontal plane, or the lower bound is
            not below the upper bound.
    """
    y_axis = -n                                            # into the shelf (horizontal: the front plane is vertical)
    z_axis = np.array([0.0, 0.0, 1.0])                     # gravity up, which lies in the vertical front plane
    x_axis = np.cross(z_axis, n)                           # right-handed (x, z, n): x points right in the image
    cube = BayCube(x_axis, y_axis, z_axis, -off, np.zeros(3), np.zeros(3))

    uv, _, visible = camera_view(points, K, T_points_cam, mask_shape(query))

    def post_x(mask: FrontBoundaryMask, name: str) -> np.ndarray:
        idx = points_in_mask(mask, uv, visible)
        b = cube.to_bay(points[idx])
        x = b[(b[:, 1] > -UPRIGHT_PLANE_TOL) & (b[:, 1] < UPRIGHT_PLANE_TOL), 0]
        if len(x) == 0:
            raise ValueError(f"no LiDAR points on the {name} upright's front post")
        return x

    x_lo = np.percentile(post_x(query.left_upright, "left"), 100 - EDGE_PERCENTILE)
    x_hi = np.percentile(post_x(query.right_upright, "right"), EDGE_PERCENTILE)
    if x_lo >= x_hi:
        raise ValueError(f"the uprights do not enclose an opening (left edge {x_lo:.3f} m >= right edge {x_hi:.3f} m)")

    def on_plane(mask: np.ndarray) -> np.ndarray:
        return cube.to_bay(pixels_on_plane(mask, K, T_points_cam, n, off))

    xa, xb = x_lo + BEAM_END_MARGIN_M, x_hi - BEAM_END_MARGIN_M     # the beam between its end connectors
    if xa >= xb:
        xa, xb = x_lo, x_hi
    sensor_z = np.atleast_2d(origins) @ z_axis

    def beam_edge(mask: FrontBoundaryMask, name: str) -> float:
        """Underside of the upper beam (name "upper") or top of the lower beam ("lower"), in bay z."""
        pct = EDGE_PERCENTILE if name == "upper" else 100 - EDGE_PERCENTILE
        b = on_plane(mask.masks_2d)
        z_pix = b[(b[:, 0] > xa) & (b[:, 0] < xb), 2]
        if len(z_pix) == 0:
            raise ValueError(f"the {name} beam mask does not span the opening between the uprights")
        edge = float(np.percentile(z_pix, pct))
        sees = (sensor_z.min() < edge - SENSOR_VIEW_MARGIN_M if name == "upper"
                else sensor_z.max() > edge + SENSOR_VIEW_MARGIN_M)
        if not sees:
            cube.edge_source[name] = "pixels"
            return edge
        b = cube.to_bay(points[points_in_mask(mask, uv, visible)])
        b = b[(b[:, 0] > xa) & (b[:, 0] < xb) & (b[:, 1] > BEAM_DEPTH_BAND_M[0]) & (b[:, 1] < BEAM_DEPTH_BAND_M[1])]
        if len(b) == 0:
            raise ValueError(f"no LiDAR points on the {name} beam's front within the opening")
        cube.edge_source[name] = "lidar"
        return float(np.percentile(b[:, 2], pct))

    uprights_z = None
    if query.lower_bound is None or query.upper_bound is None:
        uprights_z = np.concatenate([on_plane(u.masks_2d)[:, 2] for u in (query.left_upright, query.right_upright)])
    cube.edge_source.update(left="lidar", right="lidar")
    if query.lower_bound is not None and query.lower_bound.is_floor:
        z_lo = floor_height(points, uv, visible, query.lower_bound, cube, x_lo, x_hi)
        cube.edge_source["lower"] = "floor"
    elif query.lower_bound is not None:
        z_lo = beam_edge(query.lower_bound, "lower")
    else:
        z_lo = np.percentile(uprights_z, EDGE_PERCENTILE)
        cube.edge_source["lower"] = "uprights"
    if query.upper_bound is not None:
        z_hi = beam_edge(query.upper_bound, "upper")
    else:
        z_hi = np.percentile(uprights_z, 100 - EDGE_PERCENTILE)
        cube.edge_source["upper"] = "uprights"
    z_lo += SUPPORT_CLEARANCE
    z_hi -= TOP_CLEARANCE
    if z_lo >= z_hi:
        raise ValueError(f"the lower bound is not below the upper bound ({z_lo:.3f} m >= {z_hi:.3f} m)")

    cube.lo = np.array([x_lo, -CARGO_OVERHANG_M, z_lo])
    cube.hi = np.array([x_hi, BAY_DEPTH_M + CARGO_REAR_OVERHANG_M, z_hi])
    return cube


def _clip_rays(o: np.ndarray, b: np.ndarray, lo: np.ndarray, hi: np.ndarray):
    """Clip the rays o + t (b - o), t in [0, 1], to the box [lo, hi] (slab test; all in the bay frame).

    Returns (t_in, t_out) per ray; the ray crosses the box iff t_in < t_out.
    """
    d = b - o
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (lo - o) / d, (hi - o) / d
    parallel = d == 0                                        # inside the slab for all t, or never
    in_slab = (o >= lo) & (o <= hi)
    t_near = np.where(parallel, np.where(in_slab, -np.inf, np.inf), np.minimum(t1, t2))
    t_far = np.where(parallel, np.where(in_slab, np.inf, -np.inf), np.maximum(t1, t2))
    return np.maximum(t_near.max(1), 0.0), np.minimum(t_far.min(1), 1.0)


def _ray_samples(o: np.ndarray, d: np.ndarray, t0: np.ndarray, t1: np.ndarray, dims: slice, step: float = RAY_STEP_M):
    """Sample the ray segments o + t d, t in [t0, t1], every `step` m (measured over the axes `dims`), in batches.

    Yields (ray index into d, sample positions (S, 3) in the bay frame).
    """
    n_samples = np.ceil(np.linalg.norm(d[:, dims], axis=1) * (t1 - t0) / step).astype(int) + 1
    start = 0
    while start < len(n_samples):
        stop = start + max(1, int(np.searchsorted(np.cumsum(n_samples[start:]), RAY_CHUNK)))
        ns = n_samples[start:stop]
        ray = np.repeat(np.arange(len(ns)), ns)
        k = np.arange(ns.sum()) - np.repeat(np.cumsum(ns) - ns, ns)
        t = t0[start:stop][ray] + (t1 - t0)[start:stop][ray] * k / np.maximum(ns[ray] - 1, 1)
        yield start + ray, o + t[:, None] * d[start:stop][ray]
        start = stop


def occupancy_grid_2d(scans: list[LidarScan], cube: BayCube) -> np.ndarray:
    """Step 3, project-first variant: top-down occupancy grid of the bay cube.

    Cell [i, j] covers x in lo_x + [i, i + 1) * GRID_CELL_M and y in lo_y + [j, j + 1) * GRID_CELL_M (bay frame).
        UNKNOWN   initial state.
        OCCUPIED  at least one LiDAR point (of any scan) inside the cube projects into the cell.
        FREE      a LiDAR ray (sensor to return) passes over the cell inside the cube and leaves the cube without
                  passing over an OCCUPIED cell. Rays that end inside the cube end on an OCCUPIED cell, so they
                  free nothing; nor do rays blocked further along, which keeps the cells in front of an obstacle
                  UNKNOWN rather than guessing.

    Args:
        scans: LiDAR scans in the map frame.
        cube:  Bay cube from step 2.

    Returns:
        (nx, ny) int8 grid of UNKNOWN / FREE / OCCUPIED.
    """
    lo, hi = cube.lo, cube.hi
    shape = np.ceil((hi[:2] - lo[:2]) / GRID_CELL_M).astype(int)
    grid = np.full(shape, UNKNOWN, np.int8)

    def cells(xy: np.ndarray) -> np.ndarray:
        return np.clip(np.floor((xy - lo[:2]) / GRID_CELL_M).astype(int), 0, shape - 1)

    bay_pts = [cube.to_bay(s.points) for s in scans]
    for b in bay_pts:
        ij = cells(b[((b >= lo) & (b <= hi)).all(1), :2])
        grid[ij[:, 0], ij[:, 1]] = OCCUPIED

    for scan, b in zip(scans, bay_pts):
        o = cube.to_bay(scan.origin[None])[0]
        t_in, t_out = _clip_rays(o, b, lo, hi)
        exits = (t_in < t_out) & (t_out < 1.0)               # crosses the cube and its return lies beyond it
        d = b[exits] - o
        for ray, xyz in _ray_samples(o, d, t_in[exits], t_out[exits], slice(0, 2)):
            ij = cells(xyz[:, :2])
            blocked = np.zeros(len(d), bool)
            np.logical_or.at(blocked, ray, grid[ij[:, 0], ij[:, 1]] == OCCUPIED)
            free = ~blocked[ray]
            grid[ij[free, 0], ij[free, 1]] = FREE
    return grid


class OccupancyGrid3D:
    """occupancy_grid_3d built one scan at a time: add() each scan as it arrives, grid() at any point gives the same
    grid as occupancy_grid_3d over the scans added so far (the evidence of every scan is OR-ed in). grid(z_top) limits
    the grid to the part of the cube below z_top (the top of a given load), from the same evidence."""

    def __init__(self, cube: BayCube):
        self.cube = cube
        self.shape = np.ceil((cube.hi[:2] - cube.lo[:2]) / GRID_CELL_M).astype(int)
        self.vox = np.asarray(FREE_VOXEL_M)
        self.vshape = np.ceil((cube.hi - cube.lo) / self.vox).astype(int)
        self.min_z = np.full(self.shape, np.inf)          # lowest point (bay z) in each cell; inf: no point
        self.hit = np.zeros(self.vshape, bool)
        self.crossed = np.zeros(self.vshape, bool)
        self.n_scans = 0

    def _voxels(self, xyz: np.ndarray) -> np.ndarray:
        return np.clip(np.floor((xyz - self.cube.lo) / self.vox).astype(int), 0, self.vshape - 1)

    def add(self, scan: LidarScan) -> None:
        lo, hi = self.cube.lo, self.cube.hi
        b = self.cube.to_bay(scan.points)
        inside = b[((b >= lo) & (b <= hi)).all(1)]
        ij = np.clip(np.floor((inside[:, :2] - lo[:2]) / GRID_CELL_M).astype(int), 0, self.shape - 1)
        np.minimum.at(self.min_z, (ij[:, 0], ij[:, 1]), inside[:, 2])
        ijk = self._voxels(inside)
        self.hit[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True

        o = self.cube.to_bay(scan.origin[None])[0]
        t_in, t_out = _clip_rays(o, b, lo, hi)
        length = np.linalg.norm(b - o, axis=1)
        t_out = np.minimum(t_out, 1.0 - FREE_STOP_M / np.maximum(length, 1e-9))
        keep = t_in < t_out
        for _, xyz in _ray_samples(o, b[keep] - o, t_in[keep], t_out[keep], slice(0, 3), FREE_RAY_STEP_M):
            ijk = self._voxels(xyz)
            self.crossed[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
        self.n_scans += 1

    @property
    def occupied(self) -> np.ndarray:
        return np.isfinite(self.min_z)

    def grid(self, z_top: float | None = None) -> np.ndarray:
        """The grid of the cube's part below bay z = z_top (default: the whole cube). A cell is OCCUPIED if a point
        below z_top falls in it, FREE if the voxels of its column up to z_top (whole voxels: up to one voxel more)
        are free."""
        z_top = self.cube.hi[2] if z_top is None else min(z_top, self.cube.hi[2])
        nz = int(np.clip(np.ceil((z_top - self.cube.lo[2]) / self.vox[2] - 1e-9), 1, self.vshape[2]))
        column_free = (self.crossed & ~self.hit)[:, :, :nz].all(2)        # (vx, vy)
        cx = np.minimum(((np.arange(self.shape[0]) + 0.5) * GRID_CELL_M / self.vox[0]).astype(int), self.vshape[0] - 1)
        cy = np.minimum(((np.arange(self.shape[1]) + 0.5) * GRID_CELL_M / self.vox[1]).astype(int), self.vshape[1] - 1)
        grid = np.full(self.shape, UNKNOWN, np.int8)
        grid[column_free[np.ix_(cx, cy)]] = FREE
        grid[self.min_z <= z_top] = OCCUPIED
        return grid


def occupancy_grid_3d(scans: list[LidarScan], cube: BayCube, z_top: float | None = None) -> np.ndarray:
    """Step 3, trace-first variant: voxel free space of the bay cube, projected to a top-down grid.

    Occupied evidence is kept at the grid resolution: a cell is OCCUPIED if a LiDAR point (of any scan) inside the
    cube projects into it. Free evidence is traced in 3D, in voxels of FREE_VOXEL_M: a voxel is free if a ray crosses
    it (up to FREE_STOP_M before the ray's return) and no point falls in it (a point wins over any number of crossing
    rays: conservative for clearance). The free voxels are coarser than the grid because the rays are: neighbouring
    rays are ~2 cm apart across and 2.5-7 cm apart vertically at 2-6 m, so a 1 cm voxel is rarely crossed at all.
        OCCUPIED  a point projects into the cell.
        FREE      not OCCUPIED, and every voxel of the column above the cell is free: the whole height of the
                  opening was seen empty there. A ray passing over a load frees only the voxels above it, so the
                  load's column stays UNKNOWN.
        UNKNOWN   otherwise. Next to an object, FREE stops up to one voxel short of it (conservative).
    With z_top, only the part of the cube below bay z = z_top counts (points above it are ignored, the free columns
    stop there): the grid a load of that height sees, which passes under e.g. a bay sign hanging from the beam above.

    Args:
        scans: LiDAR scans in the map frame.
        cube:  Bay cube from step 2.

    Returns:
        (nx, ny) int8 grid of UNKNOWN / FREE / OCCUPIED, same cells as occupancy_grid_2d.
    """
    acc = OccupancyGrid3D(cube)
    for scan in scans:
        acc.add(scan)
    return acc.grid(z_top)


def placements(free: np.ndarray, width_m: float, depth_m: float, optimistic: bool = False) -> np.ndarray:
    """Step 4, footprint: every grid cell tried as the front-left corner of the new load's footprint.

    Cell (i, j) is a valid placement if the load's footprint, ceil(width / cell) x ceil(depth / cell) cells from
    cell (i, j) towards +x (right) and +y (into the shelf), lies inside the grid and
        - leaves UPRIGHT_GAP_M to each upright: the grid's x ends are the uprights' inner faces, so the footprint
          stays out of the outer UPRIGHT_GAP_M of the grid;
        - is free, together with a FLUE_M flue zone on its left and right (along the beam, over the footprint's
          depth): no other load within FLUE_M. The flue zones are clipped to the same inner part of the grid: the
          strips next to the uprights only need UPRIGHT_GAP_M, and they hold the uprights' own stray points.
    Each test is O(1) with a summed-area table of the not-free cells, so all cells take O(nx * ny).

    Cell quantization: sizes are rounded up to whole cells, so a placement found guarantees the footprint and its
    flue zones fit between the cells that hold points. With `optimistic`, the run of free cells across the beam
    (footprint + flue zones) may be 2 cells shorter: the points bounding it may sit anywhere in their cells, so the
    true gap can be up to 2 cells longer than its free cells; no placement then rules the fit out.

    Args:
        free:       (nx, ny) bool, cells taken as free.
        width_m:    load width along the beam (bay x).
        depth_m:    load depth into the shelf (bay y).
        optimistic: give the quantization the benefit of the doubt (see above).

    Returns:
        (nx, ny) bool, True where the load's front-left corner can go.
    """
    nx, ny = free.shape
    nw, nd = int(np.ceil(width_m / GRID_CELL_M - 1e-9)), int(np.ceil(depth_m / GRID_CELL_M - 1e-9))
    if optimistic:
        nw = max(nw - 2, 1)
    nf, nu = int(np.ceil(FLUE_M / GRID_CELL_M - 1e-9)), int(np.ceil(UPRIGHT_GAP_M / GRID_CELL_M - 1e-9))
    sat = np.zeros((nx + 1, ny + 1), np.int64)                     # sat[a, b] = number of not-free cells in [0, a) x [0, b)
    sat[1:, 1:] = (~free).cumsum(0).cumsum(1)
    i = np.arange(nx)[:, None]
    j = np.arange(ny)[None, :]
    a, b = np.clip(i - nf, nu, nx - nu), np.clip(i + nw + nf, nu, nx - nu)       # footprint + flue zones, in x
    c, d = j, np.minimum(j + nd, ny)                                              # footprint, in y
    blocked = sat[b, d] - sat[a, d] - sat[b, c] + sat[a, c]
    inside = (i >= nu) & (i + nw <= nx - nu) & (j + nd <= ny)
    return inside & (blocked == 0)


def load_top(cube: BayCube, cargo: CargoSpec) -> float:
    """Bay z up to which the footprint of `cargo` must be clear: its top, standing on the lower bound, plus
    LIFT_CLEARANCE_M. Pass it to OccupancyGrid3D.grid / occupancy_grid_3d for that cargo's grid."""
    return float(cube.lo[2] - SUPPORT_CLEARANCE + cargo.height_m + LIFT_CLEARANCE_M)


def fit_verdict(grid: np.ndarray, cube: BayCube, cargo: CargoSpec) -> tuple[CargoFitVerdict, dict]:
    """Step 4: does one more `cargo` fit in the bay cube, given its occupancy grid (made for this cargo's height:
    OccupancyGrid3D.grid(load_top(cube, cargo)))?

    Height: the cargo stands on the lower bound and must stay under the upper bound (the cube's z range plus the
    support and top clearances taken off it). Footprint: placements() over every cell, run twice:
        pessimistic  only FREE cells are free      -> a placement here: fits, sure
        optimistic   every not-OCCUPIED cell is free, and the cell quantization in the load's favour
                     -> no placement here: does not fit, sure
    Otherwise the answer hinges on UNKNOWN cells: not sure (fits_additional False, the safe answer). A height
    within HEIGHT_TOL_M of the opening is likewise not sure.

    Returns:
        The verdict, and details: available height, and the number of pessimistic / optimistic placements and one
        of each (bay-frame x, y of the footprint's front-left corner), or None.
    """
    room = (cube.hi[2] + TOP_CLEARANCE) - (cube.lo[2] - SUPPORT_CLEARANCE)
    sure_ok = placements(grid == FREE, cargo.width_m, cargo.depth_m)
    maybe_ok = placements(grid != OCCUPIED, cargo.width_m, cargo.depth_m, optimistic=True)

    def corner(ok):
        if not ok.any():
            return None
        i, j = np.argwhere(ok)[0]
        return [float(cube.lo[0] + i * GRID_CELL_M), float(cube.lo[1] + j * GRID_CELL_M)]

    info = {"height_room_m": float(room), "n_sure": int(sure_ok.sum()), "n_maybe": int(maybe_ok.sum()),
            "sure_corner": corner(sure_ok), "maybe_corner": corner(maybe_ok)}
    if cargo.height_m <= room - HEIGHT_TOL_M and sure_ok.any():
        return CargoFitVerdict(is_sure=True, fits_additional=True), info
    if cargo.height_m > room + HEIGHT_TOL_M or not maybe_ok.any():
        return CargoFitVerdict(is_sure=True, fits_additional=False), info
    return CargoFitVerdict(is_sure=False, fits_additional=False), info


def check_clearance(scans: list[LidarScan], rgb: np.ndarray, K: np.ndarray, T_points_cam: np.ndarray,
                    query: BayCubeQuery) -> BayEvaluationResult:
    """Evaluate whether each target cargo in `query` fits in the bay.

    Args:
        scans:        LiDAR scans in the map frame (scan_fusion.LidarScan), each with its sensor origin.
        rgb:          (H, W, 3) RGB image the boundary masks were segmented from.
        K:            (3, 3) camera intrinsics.
        T_points_cam: (4, 4) camera pose in the map frame.
        query:        Front-end query (boundary masks + target cargo).

    Returns:
        One CargoFitVerdict per target cargo, keyed by CargoSpec.name.
    """
    points = np.concatenate([s.points for s in scans])
    n, off, count, beam_idx = estimate_front_plane(points, K, T_points_cam, query)
    cube = bay_cube(points, K, T_points_cam, query, n, off, np.array([s.origin for s in scans]))
    acc = OccupancyGrid3D(cube)
    for scan in scans:
        acc.add(scan)
    return {c.name: fit_verdict(acc.grid(load_top(cube, c)), cube, c)[0] for c in query.cargo}
