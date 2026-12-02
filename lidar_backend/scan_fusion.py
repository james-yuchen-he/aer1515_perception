"""Multi-scan LiDAR input for the backend: scans in one map frame, odometry pose noise, and scan registration.

The robot stops at several poses across the bay and takes one LiDAR scan at each (a local map). The backend needs
every scan in the same frame *with its own sensor origin*, because free space is measured by tracing each ray from
the sensor that cast it; merging the clouds into one would lose that.

    LidarScan        points (N, 3) and sensor origin (3,), both in the map frame
    perturb_pose     planar odometry error (x, y, yaw about the sensor) on a true pose, for experiments
    register_planar  planar point-to-plane ICP (x, y, yaw) of a scan onto a reference cloud, from an initial pose:
                     corrects odometry error before fusion (a wheeled robot on a flat floor: roll, pitch and height
                     are fixed by the mount, so only x, y, yaw are estimated)

Measured reach of register_planar on the sweep datasets (170 scans per noise level, independent error per scan):
at 1 cm / 0.25 deg and 3 cm / 0.5 deg sigma every scan lands within 1 cm / 0.02 deg of the truth; at 5 cm / 1 deg
2 scans (odometry errors of 11 cm with 1.6 and 2.3 deg) stay 6-11 cm off; at 10 cm / 2 deg 11 % of the scans and at
15 cm / 3 deg 29 % converge to a wrong alignment. Those cannot be flagged by the residual or the inlier share:
the rack repeats, so a shifted alignment can fit as well as the right one. Larger odometry errors need scan-to-map
registration that starts each stop from the previous registered stop plus the short odometry step.

The map frame is the reference scan's frame (the scan taken with the image the front end used): the camera pose
the masks live in is known relative to it, so the reference pose is exact by definition and every other scan is
registered onto it.
"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

ICP_VOXEL = 0.05            # m: both clouds are thinned to one point per voxel of this size before ICP
ICP_NORMAL_K = 12           # neighbours for the reference normals (PCA)
ICP_MAX_VERTICAL_NZ = 0.7   # only near-vertical surfaces (|n_z| below this) constrain x, y, yaw (floor and ceiling
                            # points carry no planar information)
ICP_GATES = (0.5, 0.3, 0.2, 0.1, 0.1, 0.05, 0.05, 0.05)    # m: correspondence distance gate per iteration
ICP_RANGE = 12.0            # m: use scan points within this range of the sensor (the local map around the bay)
HUBER = 0.02                # m: Huber threshold on point-to-plane residuals


@dataclass
class LidarScan:
    """One LiDAR scan in the map frame."""
    points: np.ndarray      # (N, 3) returns
    origin: np.ndarray      # (3,) sensor position (every ray starts here)


def apply(T: np.ndarray, p: np.ndarray) -> np.ndarray:
    """(N, 3) points transformed by the (4, 4) pose T."""
    return p @ T[:3, :3].T + T[:3, 3]


def planar_delta(dx: float, dy: float, dyaw: float, about: np.ndarray) -> np.ndarray:
    """(4, 4) transform: rotate by dyaw about the vertical axis through `about`, then translate by (dx, dy)."""
    c, s = np.cos(dyaw), np.sin(dyaw)
    D = np.eye(4)
    D[:2, :2] = [[c, -s], [s, c]]
    D[:3, 3] = about - D[:3, :3] @ about + [dx, dy, 0.0]
    return D


def perturb_pose(T: np.ndarray, sigma_xy: float, sigma_yaw_deg: float, rng: np.random.Generator) -> np.ndarray:
    """A pose with independent Gaussian planar error (x, y in m, yaw in deg, about the sensor) added to T."""
    dx, dy = rng.normal(0.0, sigma_xy, 2)
    dyaw = np.radians(rng.normal(0.0, sigma_yaw_deg))
    return planar_delta(dx, dy, dyaw, T[:3, 3]) @ T


def voxel_thin(p: np.ndarray, size: float) -> np.ndarray:
    """One point (the first) per occupied voxel."""
    _, keep = np.unique(np.floor(p / size).astype(np.int64), axis=0, return_index=True)
    return p[np.sort(keep)]


class PlanarICP:
    """Point-to-plane ICP in (x, y, yaw) onto a fixed reference cloud (built once, reused for every scan)."""

    def __init__(self, ref_points: np.ndarray):
        ref = voxel_thin(ref_points, ICP_VOXEL)
        tree = cKDTree(ref)
        _, nn = tree.query(ref, ICP_NORMAL_K)
        nbr = ref[nn] - ref[nn].mean(1, keepdims=True)
        _, _, vt = np.linalg.svd(nbr, full_matrices=False)          # smallest singular vector = normal
        n = vt[:, -1]
        keep = np.abs(n[:, 2]) < ICP_MAX_VERTICAL_NZ
        self.ref, self.normals = ref[keep], n[keep]
        self.tree = cKDTree(self.ref)

    def register(self, scan_points_sensor: np.ndarray, T_init: np.ndarray) -> tuple[np.ndarray, dict]:
        """Refine the pose of a scan (points in its sensor frame) from T_init. Returns (T, stats)."""
        p = scan_points_sensor[np.linalg.norm(scan_points_sensor, axis=1) < ICP_RANGE]
        p = voxel_thin(p, ICP_VOXEL)
        T = T_init.copy()
        for gate in ICP_GATES:
            w_p = apply(T, p)
            d, j = self.tree.query(w_p, distance_upper_bound=gate)
            ok = np.isfinite(d)
            if ok.sum() < 50:
                break
            q, n, w_p = self.ref[j[ok]], self.normals[j[ok]], w_p[ok]
            r = np.einsum("ij,ij->i", n, w_p - q)                      # point-to-plane residuals
            arm = w_p - T[:3, 3]                                        # rotation about the sensor
            J = np.stack([n[:, 0], n[:, 1], n[:, 1] * arm[:, 0] - n[:, 0] * arm[:, 1]], 1)
            wt = np.minimum(1.0, HUBER / np.maximum(np.abs(r), 1e-9))
            A = J.T @ (J * wt[:, None])
            b = -J.T @ (r * wt)
            dx, dy, dyaw = np.linalg.solve(A + 1e-9 * np.eye(3), b)
            T = planar_delta(dx, dy, dyaw, T[:3, 3]) @ T
        w_p = apply(T, p)
        d, j = self.tree.query(w_p, distance_upper_bound=ICP_GATES[-1])
        ok = np.isfinite(d)
        res = np.abs(np.einsum("ij,ij->i", self.normals[j[ok]], w_p[ok] - self.ref[j[ok]])) if ok.any() else np.array([np.nan])
        return T, {"matched": int(ok.sum()), "inlier_fraction": float(ok.mean()),
                   "median_residual_m": float(np.median(res))}
