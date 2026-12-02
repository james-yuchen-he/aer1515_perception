"""Steps 1-2 of the clearance check: the bay's front plane, then the bay cube (the free volume of the opening).

The input is a list of views (View): each is one LiDAR scan and, if a camera image was taken at the same pose, that
image and the front end's masks in it. A scan's points are matched only to the masks of its own image, with its own
camera's visibility test; scans without an image (sweep scans, older keyframes) only feed the occupancy grid.

Step 1, front plane (estimate_front_plane): a RANSAC plane through the LiDAR points on the beam masks of every view.
    It is constrained to be vertical (rack faces are plumb): only its yaw and offset are estimated, so it can not
    tilt. One beam in one view is enough.
Step 2, bay cube (bay_cube, BayCubeBuilder): bound the front plane by the four boundaries to get the opening, then
    extrude it into the shelf by the known bay depth (plus overhang allowances in front and behind). Each edge is
    estimated in every view that shows its boundary, and the median over those views is kept:
        left / right   the uprights' sides facing the opening, from the LiDAR points on the upright masks
                       (upright_inner_edge)
        lower / upper  top of the lower beam / underside of the upper beam (beam_edge), or the floor (floor_height)

All points are in the map frame (the scenes' world frame), which must be gravity aligned (z up).
"""
import sys
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import NamedTuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root, for interface/
from interface.interface import BayCubeQuery, FrontBoundaryMask
from camera import camera_view, mask_shape, pixels_on_plane, points_in_mask
from params import (BAY_DEPTH_M, BEAM_DEPTH_BAND_M, BEAM_END_MARGIN_M, CARGO_OVERHANG_M, CARGO_REAR_OVERHANG_M,
                    EDGE_PERCENTILE, FLOOR_MAX_TILT_DEG, FRONT_DEPTH_PERCENTILE, MIN_LIDAR_POINTS,
                    PLANE_TOL, SENSOR_VIEW_MARGIN_M, SUPPORT_CLEARANCE, TOP_CLEARANCE, UPRIGHT_PLANE_TOL)
from scan_fusion import LidarScan


# --- Plane fits -------------------------------------------------------------------------------------------------------
def ransac_plane(P: np.ndarray, iters: int = 300, tol: float = PLANE_TOL, seed: int = 0):
    """Fit a plane n.p + off = 0 to the points P: try planes through 3 random points, keep the one with the most
    inliers.

    Returns:
        n (3,) unit normal pointing up (n_z >= 0), off, inlier count.
    """
    rng = np.random.default_rng(seed)
    best_n, best_off, best_count = None, None, -1
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:  # the 3 points are (almost) on a line
            continue
        n = n / np.linalg.norm(n)
        off = -n @ a
        count = int((np.abs(P @ n + off) < tol).sum())
        if count > best_count:
            best_n, best_off, best_count = n, off, count
    if best_n is None:
        raise ValueError("the points are all on a line: no plane through them")
    if best_n[2] < 0:
        best_n, best_off = -best_n, -best_off
    return best_n, best_off, best_count


def ransac_vertical_plane(P: np.ndarray, iters: int = 300, tol: float = PLANE_TOL, seed: int = 0):
    """Fit a vertical plane n.p + off = 0 (n_z = 0) to the points P: a RANSAC line fit in the top view.

    Each hypothesis is the vertical plane through 2 random points (at least `tol` apart horizontally); the one with
    the most points within `tol` wins.

    Returns:
        n (3,) horizontal unit normal, off, inlier count.
    """
    rng = np.random.default_rng(seed)
    best_n, best_off, best_count = None, None, -1
    for _ in range(iters):
        a, b = P[rng.choice(len(P), 2, replace=False)]
        d = b[:2] - a[:2]
        if np.linalg.norm(d) < tol:  # (almost) the same column: no direction
            continue
        n = np.array([-d[1], d[0], 0.0]) / np.linalg.norm(d)
        off = -n @ a
        count = int((np.abs(P @ n + off) < tol).sum())
        if count > best_count:
            best_n, best_off, best_count = n, off, count
    if best_n is None:
        raise ValueError("the beam points span no horizontal extent: no vertical plane through them")
    return best_n, best_off, best_count


# Views
@dataclass
class View:
    """One robot stop: a LiDAR scan and, if a camera image was taken there, the camera and the front end's masks in it.

    `query` is None for a scan without an image, or one whose image does not show the bay: such a view only adds its
    rays to the occupancy grid. Any of the query's boundaries may be None (not seen in this image).
    """
    scan: LidarScan
    K: np.ndarray | None = None              # (3, 3) camera intrinsics
    T_points_cam: np.ndarray | None = None   # (4, 4) camera pose in the map frame
    query: BayCubeQuery | None = None

    @property
    def has_masks(self) -> bool:
        """The view's image shows at least one of the bay's boundaries."""
        q = self.query
        return q is not None and any(m is not None for m in (q.left_upright, q.right_upright, q.upper_bound,
                                                              q.lower_bound))

    @cached_property
    def projection(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(uv, depth, visible) of the scan's points in this view's camera (see camera_view)."""
        return camera_view(self.scan.points, self.K, self.T_points_cam, mask_shape(self.query))

    def points_on(self, mask: FrontBoundaryMask) -> np.ndarray:
        """The scan's points that this view's camera sees on the mask (map frame)."""
        uv, _, visible = self.projection
        return self.scan.points[points_in_mask(mask, uv, visible)]

    def cast_on_plane(self, mask: FrontBoundaryMask, n: np.ndarray, off: float) -> np.ndarray:
        """The mask's pixels cast along this camera's rays onto the plane n.p + off = 0 (map frame)."""
        return pixels_on_plane(mask.masks_2d, self.K, self.T_points_cam, n, off)


def one_image_views(
    scans: list[LidarScan],
    K: np.ndarray,
    T_points_cam: np.ndarray,
    query: BayCubeQuery,
    image_scan: int = 0,
) -> list[View]:
    """The views of a single image: it pairs with scans[image_scan]; the other scans have no image."""
    return [View(s, K, T_points_cam, query) if i == image_scan else View(s) for i, s in enumerate(scans)]


# Step 1: front plane
class FrontPlane(NamedTuple):
    """The bay's front plane, normal.p + offset = 0 in the map frame (unpacks as n, off, inlier_count, beam_points)."""
    normal: np.ndarray       # (3,) horizontal unit normal (n_z = 0), pointing towards the camera
    offset: float
    inlier_count: int        # beam points within PLANE_TOL of the plane
    beam_points: np.ndarray  # (M, 3) the beam points the plane was fitted to (map frame)


def estimate_front_plane(views: list[View]) -> FrontPlane:
    """Step 1: the bay's front plane, from the LiDAR points each view's camera sees on its beam masks.

    In each view, the deepest beam points (beyond the FRONT_DEPTH_PERCENTILE-th percentile of that camera's depth)
    are dropped first: they are on the back of the shelf (the rear beam, seen through the gap under the decking).

    Raises:
        ValueError: If no view has a beam mask, or too few LiDAR points land on the beam masks.
    """
    beam_points = []
    for view in (v for v in views if v.has_masks):
        q = view.query
        beams = [b for b in (q.upper_bound, q.lower_bound) if b is not None and not b.is_floor]
        if not beams:
            continue
        uv, depth, visible = view.projection
        idx = np.unique(np.concatenate([points_in_mask(b, uv, visible) for b in beams]))
        if len(idx):
            # might be filtering out a lot of points especially in oblique views
            # and on the part of the beam that's further away from the camera. 
            idx = idx[depth[idx] <= np.percentile(depth[idx], FRONT_DEPTH_PERCENTILE)]
        beam_points.append(view.scan.points[idx])
    if not beam_points:
        raise ValueError("the front end must identify at least one of the upper or lower beam (the floor does not "
                         "give the front plane)")

    P = np.concatenate(beam_points)
    if len(P) < MIN_LIDAR_POINTS:
        raise ValueError(f"only {len(P)} LiDAR points on the beam mask(s) -> not enough LiDAR support")

    n, off, count = ransac_vertical_plane(P)
    camera = next(v for v in views if v.has_masks).T_points_cam[:3, 3]
    if n @ camera + off < 0:  # orient the normal towards the camera
        n, off = -n, -off
    return FrontPlane(n, off, count, P)


# Step 2: bay cube
@dataclass
class BayCube:
    """The bay's free volume, as an axis-aligned box in the bay frame.

    Bay frame axes (unit vectors in the map frame):
        x: along the front plane, horizontal, left to right as seen from the camera.
        y: into the shelf, away from the camera (the opposite of FrontPlane.normal); y = 0 on the front plane.
        z: up, along gravity (the front plane is vertical, so gravity lies in it).
    Origin: the point of the front plane closest to the map origin. So y = depth behind the front plane and z = map
    height, but x = 0 means nothing on the rack: only differences in x (widths, offsets from an upright) do.
    `lo` / `hi` are the cube's min / max corners, (x, y, z) in that frame (set by BayCubeBuilder.build).
    """
    x_axis: np.ndarray
    y_axis: np.ndarray
    z_axis: np.ndarray
    plane_off: float  # bay y of a map point p: y_axis.p + plane_off
    lo: np.ndarray
    hi: np.ndarray
    edge_source: dict = field(default_factory=dict)     # per edge: "lidar", "pixels", "floor" or a mix
    edge_estimates: dict = field(default_factory=dict)  # per edge: the per-view estimates behind its median

    @classmethod
    def from_front_plane(cls, n: np.ndarray, off: float) -> "BayCube":
        """The bay frame of the front plane n.p + off = 0 (n towards the camera); bounds are zeros until build()."""
        z_axis = np.array([0.0, 0.0, 1.0])
        x_axis = np.cross(z_axis, n)  # (x, y, z) = (z × n, -n, z) is right-handed; x points right in the image
        return cls(x_axis, -n, z_axis, -off, np.zeros(3), np.zeros(3))

    def to_bay(self, p: np.ndarray) -> np.ndarray:
        """(N, 3) points in the map frame -> (N, 3) bay-frame coordinates (x, y, z)."""
        return np.stack([p @ self.x_axis, p @ self.y_axis + self.plane_off, p @ self.z_axis], -1)


def upright_inner_edge(cube: BayCube, upright_points: np.ndarray, side: str) -> float:
    """The x coordinate (bay frame, m) of the side of the upright that faces the opening: the opening's left edge for
    the left upright, its right edge for the right upright.

    The bay frame's x runs along the rack face, so that side is the vertical plane x = (this value). It is estimated
    from the LiDAR points on the upright's mask that lie on its front post (within UPRIGHT_PLANE_TOL of the front
    plane): a near-max x for the left upright, a near-min x for the right one.

    LiDAR is dense horizontally, and its 3D points put the post's side facing the opening at the true edge (mask pixels
    cast onto the front plane would shift it inwards on oblique views).
    """
    b = cube.to_bay(upright_points)
    x = b[(b[:, 1] > -UPRIGHT_PLANE_TOL) & (b[:, 1] < UPRIGHT_PLANE_TOL), 0]
    if len(x) == 0:
        raise ValueError(f"no LiDAR points on the {side} upright's front post")
    # The side facing the opening is the right end of the left post, the left end of the right post.
    return np.percentile(x, 100 - EDGE_PERCENTILE if side == "left" else EDGE_PERCENTILE)


def beam_edge(
    which: str,
    pixels: np.ndarray,
    lidar: np.ndarray,
    span: tuple[float, float],
    sensor_z: np.ndarray,
) -> tuple[float, str]:
    """The z coordinate (bay frame, m; = map height) of the underside of the upper beam (which="upper") or the top of
    the lower beam ("lower").

    Only the part of the beam between x = span[0] and span[1] counts (its end connectors are left out). The edge
    comes from one of two sources:
        "lidar"   used if the sensor is more than SENSOR_VIEW_MARGIN_M below the upper beam's underside (or above
                  the lower beam's top), so it sees that surface: the LiDAR points on the beam mask within
                  BEAM_DEPTH_BAND_M behind the front plane then lie on the edge itself. (Mask pixels have no depth:
                  pixels of the rear beam, seen under the decking, would be cast onto the front plane at the wrong
                  height.)
        "pixels"  otherwise, the mask pixels cast onto the front plane: the LiDAR then sees only the beam's front
                  face, and its rings (~5 cm apart) would leave the edge up to a ring spacing off.

    Args:
        which:    "upper" or "lower".
        pixels:   (P, 3) the beam mask's pixels cast onto the front plane, in the bay frame.
        lidar:    (L, 3) the LiDAR points on the beam mask, in the bay frame.
        span:     (x_min, x_max) of the beam between its end connectors.
        sensor_z: (S,) bay z (height) of the LiDAR sensor(s) of the view.

    Returns:
        The edge's z, and its source.
    """
    upper = which == "upper"
    pct = EDGE_PERCENTILE if upper else 100 - EDGE_PERCENTILE  # the lowest / highest beam points

    z_pix = pixels[(pixels[:, 0] > span[0]) & (pixels[:, 0] < span[1]), 2]
    if len(z_pix) == 0:
        raise ValueError(f"the {which} beam mask does not span the opening between the uprights")
    edge = float(np.percentile(z_pix, pct))

    sensor_sees_edge = (sensor_z.min() < edge - SENSOR_VIEW_MARGIN_M if upper
                        else sensor_z.max() > edge + SENSOR_VIEW_MARGIN_M)
    if not sensor_sees_edge:
        return edge, "pixels"

    on_front_beam = ((lidar[:, 0] > span[0]) & (lidar[:, 0] < span[1])
                     & (lidar[:, 1] > BEAM_DEPTH_BAND_M[0]) & (lidar[:, 1] < BEAM_DEPTH_BAND_M[1]))
    if not on_front_beam.any():
        raise ValueError(f"no LiDAR points on the {which} beam's front within the opening")
    return float(np.percentile(lidar[on_front_beam, 2], pct)), "lidar"


def floor_height(cube: BayCube, floor_points: np.ndarray, x_lo: float, x_hi: float) -> float:
    """The z coordinate (bay frame, m; = map height) of the floor at the front of the opening, from a RANSAC plane
    through all the LiDAR points on the floor mask (the warehouse floor is assumed flat).

    The floor is a large plane the LiDAR samples densely; floor pixels cast onto the vertical front plane would not
    give its height.

    Raises:
        ValueError: If too few LiDAR points land on the floor mask, or their plane is not horizontal.
    """
    if len(floor_points) < MIN_LIDAR_POINTS:
        raise ValueError(f"only {len(floor_points)} LiDAR points on the floor mask -> not enough LiDAR support")

    n_f, off_f, _ = ransac_plane(floor_points)
    if n_f @ cube.z_axis < np.cos(np.radians(FLOOR_MAX_TILT_DEG)):
        raise ValueError(f"the floor-mask points do not form a horizontal plane "
                         f"(tilt {np.degrees(np.arccos(np.clip(n_f @ cube.z_axis, -1, 1))):.1f} deg)")

    # The plane's height at bay (x_mid, 0): the middle of the opening, on the front plane.
    front_centre = (x_lo + x_hi) / 2 * cube.x_axis - cube.plane_off * cube.y_axis
    return float(-(n_f @ front_centre + off_f) / (n_f @ cube.z_axis))


class EdgeEstimates:
    """The estimates of one cube edge: one per view that shows its boundary, and the errors of the views that failed."""

    def __init__(self, boundary: str):
        self.boundary = boundary  # e.g. "left upright", for the error message
        self.values: list[float] = []
        self.sources: list[str] = []
        self.errors: list[ValueError] = []

    def add(self, value: float, source: str) -> None:
        self.values.append(float(value))
        self.sources.append(source)

    def add_error(self, error: ValueError) -> None:
        self.errors.append(error)

    @property
    def source(self) -> str:
        """Where the estimates came from: "lidar", "pixels" or "floor"; joined by "+" if they differ."""
        return "+".join(sorted(set(self.sources)))

    def median(self) -> float:
        """The median over the views. If every view failed, the first view's error is raised."""
        if not self.values:
            raise self.errors[0] if self.errors else ValueError(f"no view identifies the {self.boundary}")
        return np.median(self.values)


class BayCubeBuilder:
    """Step 2: bound the front plane with the bay's boundaries and extrude the opening into the shelf.

    Each edge is estimated separately in every view that shows its boundary (from that view's scan, masks and
    camera), and the median over those views is kept. A view whose estimate fails is skipped for that edge.
    `self.edges` keeps each edge's EdgeEstimates.
    """

    def __init__(self, views: list[View], plane: FrontPlane):
        self.views = [v for v in views if v.has_masks]  # views without masks add nothing to the edges
        self.plane = plane
        self.cube = BayCube.from_front_plane(plane.normal, plane.offset)
        self.edges: dict[str, EdgeEstimates] = {}

    def build(self) -> BayCube:
        """The cube between the uprights, from SUPPORT_CLEARANCE above the lower bound to TOP_CLEARANCE below the upper
        bound, and from CARGO_OVERHANG_M in front of the front plane to BAY_DEPTH_M + CARGO_REAR_OVERHANG_M behind it.

        Raises:
            ValueError: If no view gives an edge, the uprights do not enclose an opening, or the lower bound is not
                below the upper bound.
        """
        x_lo = self.upright_edge("left")
        x_hi = self.upright_edge("right")
        if x_lo >= x_hi:
            raise ValueError(f"the uprights do not enclose an opening (left edge {x_lo:.3f} m >= right edge "
                             f"{x_hi:.3f} m)")

        # Keep the load's support and the upper beam's underside out of the cube.
        z_lo = self.lower_edge(x_lo, x_hi) + SUPPORT_CLEARANCE
        z_hi = self.upper_edge(x_lo, x_hi) - TOP_CLEARANCE
        if z_lo >= z_hi:
            raise ValueError(f"the lower bound is not below the upper bound ({z_lo:.3f} m >= {z_hi:.3f} m)")

        cube = self.cube
        cube.lo = np.array([x_lo, -CARGO_OVERHANG_M, z_lo])
        cube.hi = np.array([x_hi, BAY_DEPTH_M + CARGO_REAR_OVERHANG_M, z_hi])
        cube.edge_source = {name: edge.source for name, edge in self.edges.items()}
        cube.edge_estimates = {name: edge.values for name, edge in self.edges.items()}
        return cube

    def upright_edge(self, side: str) -> float:
        """The x coordinate (bay frame) of the left or right upright's side facing the opening: the median over the
        views of upright_inner_edge."""
        edge = self.edges[side] = EdgeEstimates(f"{side} upright")
        for view, mask in self._views_showing(f"{side}_upright"):
            try:
                edge.add(upright_inner_edge(self.cube, view.points_on(mask), side), "lidar")
            except ValueError as e:
                edge.add_error(e)
        return edge.median()

    def lower_edge(self, x_lo: float, x_hi: float) -> float:
        """The z coordinate (bay frame) of the lower bound, the top of the lower beam or the floor: the median over the
        views."""
        edge = self.edges["lower"] = EdgeEstimates("lower beam or floor")
        for view, mask in self._views_showing("lower_bound"):
            try:
                if mask.is_floor:
                    edge.add(floor_height(self.cube, view.points_on(mask), x_lo, x_hi), "floor")
                else:
                    z, source = self._beam_z(view, mask, "lower", x_lo, x_hi)
                    edge.add(z, source)
            except ValueError as e:
                edge.add_error(e)
        return edge.median()

    def upper_edge(self, x_lo: float, x_hi: float) -> float:
        """The z coordinate (bay frame) of the upper bound, the underside of the upper beam: the median over the
        views."""
        edge = self.edges["upper"] = EdgeEstimates("upper beam")
        for view, mask in self._views_showing("upper_bound"):
            try:
                z, source = self._beam_z(view, mask, "upper", x_lo, x_hi)
                edge.add(z, source)
            except ValueError as e:
                edge.add_error(e)
        return edge.median()

    def _views_showing(self, boundary: str) -> list[tuple[View, FrontBoundaryMask]]:
        """(view, its mask) for every view whose query has this boundary ("left_upright", "upper_bound", ...)."""
        pairs = [(view, getattr(view.query, boundary)) for view in self.views]
        return [(view, mask) for view, mask in pairs if mask is not None]

    def _beam_z(self, view: View, mask: FrontBoundaryMask, which: str, x_lo: float, x_hi: float) -> tuple[float, str]:
        """One view's beam edge (see beam_edge), over the beam between its end connectors."""
        span = (x_lo + BEAM_END_MARGIN_M, x_hi - BEAM_END_MARGIN_M)
        if span[0] >= span[1]:
            span = (x_lo, x_hi)
        pixels = self._pixels_on(view, mask)
        lidar = self.cube.to_bay(view.points_on(mask))
        sensor_z = np.atleast_2d(view.scan.origin) @ self.cube.z_axis
        return beam_edge(which, pixels, lidar, span, sensor_z)

    def _pixels_on(self, view: View, mask: FrontBoundaryMask) -> np.ndarray:
        """The mask's pixels cast onto the front plane (bay frame)."""
        return self.cube.to_bay(view.cast_on_plane(mask, self.plane.normal, self.plane.offset))


def bay_cube(views: list[View], plane: FrontPlane) -> BayCube:
    """Step 2: the bay cube from the views and the front plane (see BayCubeBuilder)."""
    return BayCubeBuilder(views, plane).build()
