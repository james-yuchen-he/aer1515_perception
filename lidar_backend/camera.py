"""Link LiDAR points and image masks: project points into the camera, test visibility, cast mask pixels onto a plane.

Every scan's points are matched to the masks only where the camera could see them (a z-buffer test): scans from
other poses see behind the uprights and beams, and those points would otherwise land on the masks. Removing the test
(2026-12-01, log/2026-12-01_visibility_ablation.md) left single-scan results unchanged but, with the sweep, moved the
upright edges up to 0.8 in into the opening and added 2 wrong "does not fit" verdicts: the plane-distance filters in
bay_cube do not catch hidden parts of the post and shelf that lie within 8 cm of the front plane.
"""
import numpy as np
from scipy.ndimage import minimum_filter

from params import VISIBLE_BAND, VISIBLE_RADIUS_PX


def to_camera(T_points_cam: np.ndarray, K: np.ndarray, points: np.ndarray):
    """(N, 3) points -> (N, 2) pixel coordinates (u, v) and (N,) depth along the camera axis (OpenCV camera)."""
    p_cam = (points - T_points_cam[:3, 3]) @ T_points_cam[:3, :3]
    uv = p_cam[:, :2] / p_cam[:, 2:3] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    return uv, p_cam[:, 2]


def camera_view(points: np.ndarray, K: np.ndarray, T_points_cam: np.ndarray, shape: tuple[int, int]):
    """Project the points into the image and flag the ones the camera can see.

    Visibility is a z-buffer test on the points themselves: a point is visible if no other point within
    VISIBLE_RADIUS_PX pixels is more than VISIBLE_BAND nearer the camera.

    Returns:
        uv:      (N, 2) pixel coordinates.
        depth:   (N,) depth along the camera axis.
        visible: (N,) True for points in front of the camera, inside the image and not hidden behind other points.
    """
    H, W = shape
    uv, depth = to_camera(T_points_cam, K, points)
    u, v = np.floor(uv[:, 0]).astype(int), np.floor(uv[:, 1]).astype(int)
    inside = (depth > 0.1) & (u >= 0) & (u < W) & (v >= 0) & (v < H)

    nearest = np.full((H, W), np.inf)  # depth of the nearest point in each pixel
    np.minimum.at(nearest, (v[inside], u[inside]), depth[inside])
    nearest_around = minimum_filter(nearest, size=2 * VISIBLE_RADIUS_PX + 1, mode="constant", cval=np.inf)

    visible = inside.copy()
    visible[inside] = depth[inside] <= nearest_around[v[inside], u[inside]] + VISIBLE_BAND
    return uv, depth, visible


def mask_shape(query) -> tuple[int, int]:
    """(H, W) of the query's masks."""
    masks = (query.left_upright, query.right_upright, query.upper_bound, query.lower_bound)
    return np.asarray(next(m for m in masks if m is not None).masks_2d).shape[-2:]


def _merged(masks_2d) -> np.ndarray:
    """A (H, W) mask, or the union of a (N, H, W) stack."""
    m = np.asarray(masks_2d, bool)
    return m.any(0) if m.ndim == 3 else m


def points_in_mask(mask, uv: np.ndarray, visible: np.ndarray) -> np.ndarray:
    """Indices of the camera-visible points whose projection lands on a FrontBoundaryMask (a stack: on any of them).

    Args:
        mask:    FrontBoundaryMask.
        uv:      (N, 2) pixel coordinates of the points (camera_view).
        visible: (N,) camera visibility of the points (camera_view).
    """
    m = _merged(mask.masks_2d)
    idx = np.where(visible)[0]
    return idx[m[np.floor(uv[idx, 1]).astype(int), np.floor(uv[idx, 0]).astype(int)]]


def pixels_on_plane(
    mask: np.ndarray,
    K: np.ndarray,
    T_points_cam: np.ndarray,
    n: np.ndarray,
    off: float,
) -> np.ndarray:
    """Cast every pixel of a (H, W) or (N, H, W) mask along its camera ray onto the plane n.x + off = 0.

    Returns:
        (M, 3) intersection points, for the pixels whose ray meets the plane in front of the camera.
    """
    v, u = np.nonzero(_merged(mask))
    rays = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0], (v + 0.5 - K[1, 2]) / K[1, 1], np.ones(len(u))], -1)
    rays = rays @ T_points_cam[:3, :3].T
    cam = T_points_cam[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = -(n @ cam + off) / (rays @ n)
    ok = np.isfinite(t) & (t > 0)
    return cam + t[ok, None] * rays[ok]
