"""Drive the robot through a fire-code rack scene with the keyboard and run the whole clearance pipeline on demand:
press P and the robot takes a LiDAR keyframe and a camera image, registers the keyframe onto its local map
(scan-to-map planar ICP), segments the rack with SAM 3, asks GPT which masks bound the queried bay, estimates the 3D
bay box from the masks and the fused LiDAR keyframes, and builds the bay's occupancy grid. Every step is shown in
the sim window as it completes.

    cd isaac_sim && env/bin/python teleop_rack.py                       # scene 0 of the 60 deg sweep dataset
    cd isaac_sim && env/bin/python teleop_rack.py --dataset ../isaac_sim_scenes/firecode_rack_scenes_hard_25_sweep --scene 3
    cd isaac_sim && env/bin/python teleop_rack.py --odom_noise 0.05 1.0 --odom_drift 1.0      # worse odometry
    cd isaac_sim && env/bin/python teleop_rack.py --autodrive 0,0,30 P 0,0,40 0.5,0,2 P 0,0,40
                                                # scripted drive instead of the keyboard ("P" = press P; a
                                                # viewport capture after every segment), then save and quit

The scene is rebuilt with the dataset's own generator command (the last line of its generation.log) plus --scene N,
so it is the same rack, loads and signs as that dataset scene, and the robot starts at the scene's reference pose.
SAM 3 and GPT run in vlm_frontend/frontend_server.py in the dl conda env (started here, SAM 3 loaded once; needs
OPENAI_API_KEY); the LiDAR backend (lidar_backend/clearance_check.py) runs inside the sim.

Keys (click the viewport first so the app window has keyboard focus)
    W / S  or  Up / Down        drive forward / back (Shift: 3x faster)
    A / D  or  Left / Right     turn left / right
    [ / ]                       previous / next bay to ask about (its sign number goes into the GPT prompt)
    P                           run the pipeline (waits until the robot has stood still for two LiDAR scans)
    R                           registration on / off (off: keyframes are fused at their odometry pose)
    K                           odometry kick: a 10 cm / 2 deg jump in odometry (wheel slip), for ICP to correct
    L                           live scan on / off
    V                           viewport: chase camera / free camera
    Esc                         save the session and quit (closing the window also saves)

The pipeline, per P press (one keyframe each; the map and the 3D steps use all keyframes so far)
  0. Keyframe: a LiDAR scan from a standstill and the robot camera's image (1280 x 960, 90 deg, the dataset
     camera's mount). The first keyframe defines the map frame and is anchored to the world (like the dataset's
     reference scan); every later one starts from the previous keyframe's registered pose plus the odometry step
     and is refined by planar ICP against the map (all keyframes, thinned, within ICP range).
  1. SAM 3: upright and beam masks, named U<k> / B<k> and drawn (vlm_frontend/main.py segment_parts, annotate).
  2. GPT: the annotated image and the prompt for the selected bay; the answer names the left / right upright and
     the upper / lower beam masks (main.py ask_vlm).
  3. 3D bay box: front plane and bay cube from the picked masks and the fused keyframes, with the camera at its
     registered pose (clearance_check.estimate_front_plane, bay_cube); errors against the true opening.
  4. Occupancy grid: clearance_check.occupancy_grid_3d over all keyframes, next to the truth on the same cells
     (a cell is occupied if a load, pallet or sign overlaps its column inside the cube).
Odometry: kinematic driving (no physics); odometry integrates the same motion with noise: per metre driven,
Gaussian x / y error of --odom_noise[0] m and yaw error of --odom_noise[1] deg (both grow with the square root of
the distance), a systematic yaw drift of --odom_drift deg per metre, and a little yaw error per degree turned.

Viewport (Isaac debug draw: overlays, the sensors do not see them)
    map points coloured by height (blue low, yellow high; floor left out); each new keyframe for 3 s at its odometry
    prior (red) and after ICP (green); the live scan (white, at the current estimated pose); keyframe paths: true
    (blue), odometry only (red), registered (green); the estimated bay box (yellow), the true opening (white), and
    the occupancy grid on the box floor (light blue FREE, magenta OCCUPIED).
Window "Pipeline": status, then one section per step (SAM 3 masks; GPT prompt, answer and picked masks; 3D box
projected into the image with its errors; occupancy grid next to the truth), and the floor map with the paths.

Output: results/<ts>_teleop/ with the generated scene (<dataset>/scene_NNN/), pipeline_NN/ per P press (rgb.png,
annotated.png, masks.npz, gpt_request.json, gpt_response.json, picks.png, box.png, grid.png, grid.npy,
result.json), teleop_session.npz (keyframe scans in their LiDAR frames, true / odometry / prior / registered poses),
teleop_session.json (per keyframe ICP stats and pose errors, per run results), teleop_map.png,
frontend_server.log.
"""
import argparse, json, os, queue, shlex, socket, subprocess, sys, threading, time, traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path[:0] = [str(PROJECT), str(PROJECT / "lidar_backend")]
import clearance_check as cc                                         # noqa: E402
from interface.interface import BayCubeQuery, FrontBoundaryMask      # noqa: E402
from scan_fusion import ICP_RANGE, LidarScan, PlanarICP, apply, voxel_thin  # noqa: E402

MAP_VOXEL = 0.05            # m: map points (one per voxel)
ICP_REF_VOXEL = 0.08        # m: the ICP reference is the map near the robot thinned to this (the map gets denser with
                            # every keyframe, and the reference normals are recomputed for each one)
DRAW_VOXEL = 0.12           # m: map points drawn in the viewport
DRAW_MAX = 60_000           # most map points drawn (redrawing them costs ~2 us each)
FLOOR_Z = 0.08              # m: map points below this are floor (not drawn)
ROBOT_R, ROBOT_DZ = 0.65, -0.2   # LiDAR returns within ROBOT_R horizontally and ROBOT_DZ below the sensor: own body
OCC_CELL, OCC_SIZE = 0.10, 60.0  # m: floor map cell and side
OBST_Z = (0.10, 2.0)        # m: returns in this height band are floor-map obstacles
L_HIT, L_FREE, L_MIN, L_MAX = 0.85, -0.4, -2.0, 3.5
ROT_NOISE = 0.1             # deg of odometry yaw error per sqrt(deg) turned
KICK = (0.10, 2.0)          # m, deg
FLASH_S = 3.0               # s: a new keyframe is shown at its odometry prior and registered pose this long
CAM_SETTLE_FRAMES = 30      # renders after re-enabling the robot camera before its image is read
IN = 0.0254
GREY, WHITE, BLACK = (189, 189, 189), (255, 255, 255), (34, 34, 34)
C_TRUE, C_ODOM, C_REG = (40, 110, 255), (230, 50, 50), (30, 170, 60)
PICK_COLOURS = {"left_upright": (230, 40, 40), "right_upright": (40, 110, 255), "upper_beam": (255, 200, 0),
                "lower_beam": (40, 200, 80)}
FIELDS = tuple(PICK_COLOURS)
GEN_DROP = {"--n": 1, "--start": 1, "--out": 1, "--scene": 1, "--sweep": 0, "--sweep_step": 1, "--sweep_margin": 1,
            "--sweep_dist": 1, "--live": 1}


# ---------------------------------------------------------------- poses and odometry
def yaw_T(x: float, y: float, yaw: float, z: float = 0.0) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:3, 3] = x, y, z
    return T


def yaw_of(T: np.ndarray) -> float:
    return float(np.arctan2(T[1, 0], T[0, 0]))


def pose_error(T: np.ndarray, T_true: np.ndarray) -> tuple[float, float]:
    """(horizontal position error in m, yaw error in deg)."""
    dyaw = (yaw_of(T) - yaw_of(T_true) + np.pi) % (2 * np.pi) - np.pi
    return float(np.linalg.norm(T[:2, 3] - T_true[:2, 3])), float(np.degrees(dyaw))


class Odometry:
    """Planar wheel odometry: integrates commanded body motion (forward distance, yaw) with noise."""

    def __init__(self, pose, noise_xy, noise_yaw_deg, drift_deg_per_m, rng):
        self.pose = np.array(pose, float)
        self.a, self.b, self.drift, self.rng = noise_xy, noise_yaw_deg, drift_deg_per_m, rng

    @staticmethod
    def integrate(pose, fwd, lat, dyaw):
        mid = pose[2] + dyaw / 2
        return pose + [fwd * np.cos(mid) - lat * np.sin(mid), fwd * np.sin(mid) + lat * np.cos(mid), dyaw]

    def step(self, fwd: float, dyaw: float):
        d, r = self.rng.normal(0.0, 1.0, 4), np.sqrt(abs(fwd))
        noisy_yaw = dyaw + np.radians(self.b * r * d[2] + self.drift * abs(fwd)
                                      + ROT_NOISE * np.sqrt(abs(np.degrees(dyaw))) * d[3])
        self.pose = self.integrate(self.pose, fwd + self.a * r * d[0], self.a * r * d[1], noisy_yaw)

    def kick(self):
        self.pose = self.integrate(self.pose, 0.0, KICK[0], np.radians(KICK[1]))


# ---------------------------------------------------------------- bay openings and truth
def to_world(cube, x, y, z):
    """Bay-frame coordinates -> points in the cube's frame (inverse of BayCube.to_bay)."""
    x, y, z = np.broadcast_arrays(*(np.asarray(v, float) for v in (x, y, z)))
    return (x[..., None] * cube.x_axis + (y - cube.plane_off)[..., None] * cube.y_axis + z[..., None] * cube.z_axis)


def truth_grid(objects, cube) -> np.ndarray:
    """True occupancy of the grid cells: a non-rack object overlaps the cell's column inside the cube."""
    shape = np.ceil((cube.hi[:2] - cube.lo[:2]) / cc.GRID_CELL_M).astype(int)
    X, Y = np.meshgrid(cube.lo[0] + (np.arange(shape[0]) + 0.5) * cc.GRID_CELL_M,
                       cube.lo[1] + (np.arange(shape[1]) + 0.5) * cc.GRID_CELL_M, indexing="ij")
    lo_w, hi_w = to_world(cube, X, Y, cube.lo[2]), to_world(cube, X, Y, cube.hi[2])
    xy, z_lo, z_hi = (lo_w[..., :2] + hi_w[..., :2]) / 2, lo_w[..., 2], hi_w[..., 2]
    occ = np.zeros(shape, bool)
    for o in objects:
        if o["category"] in ("rack_beam", "rack_upright"):
            continue
        R, c, h = np.array(o["R"]), np.array(o["center"]), np.array(o["size"]) / 2
        local = (xy - c[:2]) @ R[:2, :2]
        occ |= (np.abs(local) <= h[:2]).all(-1) & (o["aabb_min"][2] < z_hi) & (o["aabb_max"][2] > z_lo)
    return occ


def openings_of(scene: dict, face_x: float) -> list[dict]:
    """Every bay opening (bay x level) with its true cube (rack faces +x: bay x = world y, into the shelf = -x)."""
    out = []
    for bay in scene["bays"]:
        ya, yb = bay["clear_y_range"]
        for lv in bay["levels"]:
            cube = cc.BayCube(np.array([0.0, 1.0, 0.0]), np.array([-1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]),
                              float(face_x),
                              np.array([ya, -cc.CARGO_OVERHANG_M, lv["support_z"] + cc.SUPPORT_CLEARANCE]),
                              np.array([yb, cc.BAY_DEPTH_M, lv["beam_above_bottom_z"] - cc.TOP_CLEARANCE]))
            out.append(dict(bay=bay["bay"], level=lv["level"], number=lv["number"], cube=cube, clear_y=(ya, yb),
                            support_z=lv["support_z"], top_z=lv["beam_above_bottom_z"],
                            name=f"bay {lv['number']} (rack bay {bay['bay']}, level {lv['level']}, {bay['beam_in']} in)"))
    return out


def cube_errors(cube, opening) -> dict:
    """Estimated box edges vs the true opening, in inches (world y for left / right, world z at the front face)."""
    zm, xm = (cube.lo[2] + cube.hi[2]) / 2, (cube.lo[0] + cube.hi[0]) / 2
    ys = np.sort([to_world(cube, x, 0.0, zm)[1] for x in (cube.lo[0], cube.hi[0])])
    return {"left_in": (ys[0] - opening["clear_y"][0]) / IN, "right_in": (ys[1] - opening["clear_y"][1]) / IN,
            "bottom_in": (to_world(cube, xm, 0.0, cube.lo[2] - cc.SUPPORT_CLEARANCE)[2] - opening["support_z"]) / IN,
            "top_in": (to_world(cube, xm, 0.0, cube.hi[2] + cc.TOP_CLEARANCE)[2] - opening["top_z"]) / IN}


def grid_scores(grid, truth) -> dict:
    free, occ = grid == cc.FREE, grid == cc.OCCUPIED
    tf = ~truth
    return dict(free_seen=float((free & tf).sum() / max(tf.sum(), 1)),
                free_precision=float((free & tf).sum() / max(free.sum(), 1)) if free.any() else float("nan"),
                load_as_free=float((free & truth).sum() / max(truth.sum(), 1)),
                load_seen=float((occ & truth).sum() / max(truth.sum(), 1)))


# ---------------------------------------------------------------- mapping
def voxel_keys(p: np.ndarray, size: float) -> np.ndarray:
    i = np.floor(p / size).astype(np.int64) + (1 << 20)
    return (i[:, 0] << 42) | (i[:, 1] << 21) | i[:, 2]


@dataclass
class Keyframe:
    points: np.ndarray          # (N, 3) float32, LiDAR frame
    T_true: np.ndarray
    T_odom: np.ndarray
    T_prior: np.ndarray
    T_reg: np.ndarray
    registered: bool
    icp: dict = field(default_factory=dict)
    sec: float = 0.0


class Mapper:
    """Keyframes -> registered map and floor map. Pure numpy (runs in the pipeline thread)."""

    def __init__(self, center_xy):
        self.keyframes: list[Keyframe] = []
        self.map_keys = np.empty(0, np.int64)
        self.map_pts = np.empty((0, 3), np.float32)
        n = int(OCC_SIZE / OCC_CELL)
        self.logodds = np.zeros((n, n), np.float32)
        self.occ_origin = np.asarray(center_xy, float) - OCC_SIZE / 2

    def prior(self, T_odom: np.ndarray) -> np.ndarray:
        k = self.keyframes[-1]
        return k.T_reg @ np.linalg.inv(k.T_odom) @ T_odom

    def add(self, points, T_true, T_odom, register: bool) -> Keyframe:
        t0 = time.time()
        icp = {}
        if not self.keyframes:                                       # the map frame: anchored to the world
            T_prior = T_reg = T_true.copy()
        else:
            T_prior = T_reg = self.prior(T_odom)
            near = np.linalg.norm(self.map_pts[:, :2] - T_prior[:2, 3], axis=1) < ICP_RANGE + 1.0
            if register and near.sum() >= 200:
                T_reg, icp = PlanarICP(voxel_thin(self.map_pts[near], ICP_REF_VOXEL)).register(points, T_prior)
                icp["correction_m"], icp["correction_deg"] = pose_error(T_reg, T_prior)
        world = apply(T_reg, points).astype(np.float32)
        self._add_map(world)
        self._add_floor(world, T_reg[:3, 3])
        kf = Keyframe(points, T_true, T_odom, T_prior, T_reg, bool(icp), icp, time.time() - t0)
        self.keyframes.append(kf)
        return kf

    def scans(self) -> list[LidarScan]:
        return [LidarScan(apply(k.T_reg, k.points), k.T_reg[:3, 3]) for k in self.keyframes]

    def _add_map(self, world):
        k, first = np.unique(voxel_keys(world, MAP_VOXEL), return_index=True)
        new = ~np.isin(k, self.map_keys)
        self.map_keys = np.concatenate([self.map_keys, k[new]])
        self.map_pts = np.concatenate([self.map_pts, world[first[new]]])

    def _add_floor(self, world, origin):
        p = voxel_thin(world[world[:, 2] < OBST_Z[1]], MAP_VOXEL)
        n = self.logodds.shape[0]
        cell = lambda xy: np.floor((xy - self.occ_origin) / OCC_CELL).astype(int)      # noqa: E731
        d = p[:, :2] - origin[:2]
        length = np.linalg.norm(d, axis=1)
        ns = np.maximum(np.ceil((length - OCC_CELL) / (OCC_CELL / 2)).astype(int), 0)
        ray = np.repeat(np.arange(len(p)), ns)
        k = np.arange(ns.sum()) - np.repeat(np.cumsum(ns) - ns, ns)
        s = (k + 0.5) * (OCC_CELL / 2) / np.maximum(length[ray], 1e-9)
        free = cell(origin[:2] + s[:, None] * d[ray])
        hit = cell(p[p[:, 2] > OBST_Z[0], :2])

        def flat(ij):
            ij = ij[((ij >= 0) & (ij < n)).all(1)]
            return np.unique(ij[:, 0] * n + ij[:, 1])
        hit_f = flat(hit)
        free_f = np.setdiff1d(flat(free), hit_f)
        lo = self.logodds.reshape(-1)
        lo[free_f] += L_FREE
        lo[hit_f] += L_HIT
        np.clip(lo, L_MIN, L_MAX, out=lo)

    def snapshot(self) -> dict:
        """What the GUI draws of the map, as independent copies."""
        kfs = self.keyframes
        m = voxel_thin(self.map_pts[self.map_pts[:, 2] > FLOOR_Z], DRAW_VOXEL)
        if len(m) > DRAW_MAX:
            m = m[np.random.default_rng(0).choice(len(m), DRAW_MAX, replace=False)]
        last = kfs[-1]
        thin = voxel_thin(last.points, DRAW_VOXEL)
        thin = thin[apply(last.T_reg, thin)[:, 2] > FLOOR_Z]
        return dict(n=len(kfs), T_true=np.stack([k.T_true for k in kfs]), T_odom=np.stack([k.T_odom for k in kfs]),
                    T_reg=np.stack([k.T_reg for k in kfs]), last=last,
                    last_prior=apply(last.T_prior, thin), last_reg=apply(last.T_reg, thin),
                    map_draw=m, logodds=self.logodds.copy(), map_points=len(self.map_pts))


# ---------------------------------------------------------------- front-end client (SAM 3 + GPT server)
class FrontendClient:
    """Line-JSON client of vlm_frontend/frontend_server.py; a reader thread sorts its events by request id."""

    def __init__(self, port_file: Path, timeout: float = 120.0):
        self.status, self.ready, self.events = "connecting", False, {}
        self.lock = threading.Lock()
        self.f = None
        threading.Thread(target=self._connect, args=(port_file, timeout), daemon=True).start()

    def _connect(self, port_file, timeout):
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                port = int(Path(port_file).read_text())
                self.f = socket.create_connection(("127.0.0.1", port)).makefile("rw", encoding="utf-8")
                break
            except (OSError, ValueError):
                time.sleep(0.5)
        else:
            self.status = f"not reachable (see frontend_server.log)"
            return
        self.status = "loading SAM 3"
        for line in self.f:
            m = json.loads(line)
            if m["event"] == "ready":
                self.ready, self.status = True, f"ready (SAM 3 loaded in {m['sec']:.0f} s)"
                continue
            with self.lock:
                self.events.setdefault(m["id"], queue.Queue()).put(m)
        self.ready, self.status = False, "server exited (see frontend_server.log)"
        with self.lock:
            for q in self.events.values():
                q.put(dict(event="error", stage="server", message="front-end server exited"))

    def run(self, rid: int, **req):
        """Send a request and yield its events until the GPT answer or an error."""
        with self.lock:
            q = self.events.setdefault(rid, queue.Queue())
        self.f.write(json.dumps(dict(id=rid, **req)) + "\n")
        self.f.flush()
        while True:
            m = q.get()
            yield m
            if m["event"] in ("gpt", "error"):
                return


# ---------------------------------------------------------------- images for the window
def rgba(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img)
    if img.shape[2] == 4:
        return np.ascontiguousarray(img.astype(np.uint8))
    return np.ascontiguousarray(np.dstack([img.astype(np.uint8), np.full(img.shape[:2], 255, np.uint8)]))


def font(size=22):
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def picks_image(rgb: np.ndarray, picks: dict) -> np.ndarray:
    """The picked masks filled in their field colour, with the field name and mask tag. picks: field -> (tag, mask)."""
    from PIL import Image, ImageDraw
    from scipy import ndimage
    out = rgb.astype(float)
    for fld, v in picks.items():
        if v is None:
            continue
        _, m = v
        c = np.array(PICK_COLOURS[fld], float)
        out[m] = 0.45 * out[m] + 0.55 * c
        out[m & ~ndimage.binary_erosion(m, iterations=3)] = c
    im = Image.fromarray(out.astype(np.uint8))
    d = ImageDraw.Draw(im)
    for fld, v in picks.items():
        if v is None:
            continue
        tag, m = v
        dist = ndimage.distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1]
        y, x = np.unravel_index(dist.argmax(), dist.shape)
        text = f"{fld.replace('_', ' ')}: {tag}"
        box = d.textbbox((x, y), text, font=font(), anchor="mm")
        d.rectangle([box[0] - 4, box[1] - 3, box[2] + 4, box[3] + 3], fill=PICK_COLOURS[fld])
        d.text((x, y), text, font=font(), anchor="mm", fill=(0, 0, 0))
    return np.asarray(im)


def project(P, T_cam, K):
    Pc = (np.atleast_2d(P) - T_cam[:3, 3]) @ T_cam[:3, :3]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = (Pc @ K.T)[:, :2] / Pc[:, 2:3]
    return uv, Pc[:, 2]


def cube_edges(cube):
    (x0, y0, z0), (x1, y1, z1) = cube.lo, cube.hi
    C = to_world(cube, *np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]).T)
    edges = [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1]
    front = [(a, b) for a, b in edges if not (a & 2) and not (b & 2)]           # y = lo (towards the aisle)
    return C, edges, front


def box_image(rgb, K, T_cam, cube, opening) -> np.ndarray:
    """RGB with the estimated box (yellow; its aisle-side face thick) and the true opening's front face (white)."""
    from PIL import Image, ImageDraw
    im = Image.fromarray(rgb)
    d = ImageDraw.Draw(im)

    def lines(P, pairs, colour, width):
        uv, z = project(P, T_cam, K)
        for a, b in pairs:
            if z[a] > 0.05 and z[b] > 0.05:
                d.line([tuple(uv[a]), tuple(uv[b])], fill=colour, width=width)
    t = opening["cube"]
    ya, yb = opening["clear_y"]
    F = to_world(t, np.array([ya, yb, yb, ya]), 0.0, np.array([opening["support_z"]] * 2 + [opening["top_z"]] * 2))
    lines(F, [(0, 1), (1, 2), (2, 3), (3, 0)], (255, 255, 255), 3)
    C, edges, front = cube_edges(cube)
    lines(C, [e for e in edges if e not in front], (255, 210, 0), 2)
    lines(C, front, (255, 210, 0), 5)
    return np.asarray(im)


def grid_image(grid=None, truth=None) -> np.ndarray:
    """(H, W, 3): x along the bay to the right, the front plane at the bottom, the back of the shelf at the top."""
    if grid is not None:
        img = np.full(grid.shape + (3,), GREY, np.uint8)
        img[grid == cc.FREE], img[grid == cc.OCCUPIED] = WHITE, BLACK
    else:
        img = np.full(truth.shape + (3,), WHITE, np.uint8)
        img[truth] = BLACK
    return img.transpose(1, 0, 2)[::-1]


def bay_panel(grid, truth, cube, scale=2) -> np.ndarray:
    """Estimated grid | truth, front plane dotted red."""
    a, b = grid_image(grid=grid), grid_image(truth=truth)
    img = np.concatenate([a, np.full((a.shape[0], 8, 3), 90, np.uint8), b], 1).repeat(scale, 0).repeat(scale, 1)
    row = (a.shape[0] - 1 - int(round(-cube.lo[1] / cc.GRID_CELL_M))) * scale        # front plane (y = 0)
    if 0 <= row < img.shape[0]:
        img[row, ::6] = (214, 39, 40)
        img[row, 1::6] = (214, 39, 40)
    return rgba(img)


def draw_path(img, px, color, width=1):
    """Polyline (N, 2) of (col, row) pixels."""
    h, w = img.shape[:2]
    for p0, p1 in zip(px[:-1], px[1:]):
        n = int(np.ceil(np.abs(p1 - p0).max() * 2)) + 1
        q = p0 + np.linspace(0, 1, n)[:, None] * (p1 - p0)
        for dc in range(-(width // 2), width - width // 2):
            for dr in range(-(width // 2), width - width // 2):
                c, r = np.round(q[:, 0]).astype(int) + dc, np.round(q[:, 1]).astype(int) + dr
                ok = (c >= 0) & (c < w) & (r >= 0) & (r < h)
                img[r[ok], c[ok]] = color


def map_panel(logodds, origin, paths, markers, segment=None, max_px=(720, 520)) -> np.ndarray:
    """Floor map, x to the right and y up. paths: [(xy (N, 2), rgb)]; markers: [(xy, yaw, rgb)]; segment: (2, 2) xy."""
    known = np.abs(logodds) > 1e-3
    for xy, _ in paths:                                              # keep the paths in view
        ij = np.floor((np.asarray(xy) - origin) / OCC_CELL).astype(int)
        ij = ij[((ij >= 0) & (ij < logodds.shape[0])).all(1)]
        known[ij[:, 0], ij[:, 1]] = True
    i, j = np.nonzero(known)
    if len(i) == 0:
        i, j = np.array([0, logodds.shape[0] - 1]), np.array([0, logodds.shape[1] - 1])
    i0, i1 = max(i.min() - 10, 0), min(i.max() + 11, logodds.shape[0])
    j0, j1 = max(j.min() - 10, 0), min(j.max() + 11, logodds.shape[1])
    sub = logodds[i0:i1, j0:j1].T[::-1]                              # rows: y descending; cols: x
    g = np.where(sub < 0, 189 + (255 - 189) * np.minimum(-sub / 2, 1), 189 - (189 - 34) * np.minimum(sub / 2, 1))
    img = np.repeat(g[..., None], 3, 2).astype(np.uint8)
    scale = min(max_px[0] / img.shape[1], max_px[1] / img.shape[0])
    img = img[(np.arange(int(img.shape[0] * scale)) / scale).astype(int)][:, (np.arange(int(img.shape[1] * scale)) / scale).astype(int)]
    x0, y1 = origin[0] + i0 * OCC_CELL, origin[1] + j1 * OCC_CELL

    def px(xy):
        xy = np.atleast_2d(xy)
        return np.stack([(xy[:, 0] - x0) / OCC_CELL * scale, (y1 - xy[:, 1]) / OCC_CELL * scale], 1)
    if segment is not None:
        draw_path(img, px(segment), (255, 150, 0), 4)
    for xy, color in paths:
        if len(xy) > 1:
            draw_path(img, px(xy), color, 2)
        for q in px(xy):
            draw_path(img, np.array([q - 2, q + 2]), color, 3)
    for xy, yaw, color in markers:
        tip = np.asarray(xy) + 0.6 * np.array([np.cos(yaw), np.sin(yaw)])
        draw_path(img, px(np.stack([xy, tip])), color, 3)
    return rgba(img)


# ---------------------------------------------------------------- the pipeline (worker thread)
class PipelineThread(threading.Thread):
    """Runs one pipeline per job (P press) and publishes every step's result in `state` as it completes."""

    def __init__(self, mapper: Mapper, frontend: FrontendClient, openings, objects, K, run_dir: Path, fe_opts: dict):
        super().__init__(daemon=True)
        self.mapper, self.frontend, self.openings, self.objects, self.K = mapper, frontend, openings, objects, K
        self.run_dir, self.fe_opts = run_dir, fe_opts
        self.jobs, self.busy, self.runs = queue.Queue(), False, []
        self.state = dict(version=0, step="idle")

    def publish(self, **kw):
        new = dict(self.state)
        new.update(kw)
        new["version"] += 1
        self.state = new                                             # one reference swap: the GUI sees whole states

    def run(self):
        while (job := self.jobs.get()) is not None:
            self.busy = True
            try:
                self.pipeline(**job)
            except Exception:
                err = traceback.format_exc()
                print(err, flush=True)
                self.publish(step="failed", error=err.strip().splitlines()[-1])
            self.busy = False

    def pipeline(self, points, T_true, T_odom, register, rgb, T_lidar_cam, sel):
        from PIL import Image
        n = len(self.runs)
        o = self.openings[sel]
        out = self.run_dir / f"pipeline_{n:02d}"
        out.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb).save(out / "rgb.png")
        res = dict(run=n, bay=o["number"], opening=o["name"])
        self.runs.append(res)
        self.publish(step="0. keyframe: registering the scan", run=n, bay=o["number"], opening=sel, rgb=rgb,
                     sam=None, gpt=None, picks=None, box=None, grid=None, error=None, t_step=time.time())

        # 0. keyframe
        kf = self.mapper.add(points, T_true, T_odom, register)
        T_cam = kf.T_reg @ T_lidar_cam                               # camera pose in the map frame
        res["keyframe"] = dict(index=len(self.mapper.keyframes) - 1, icp=kf.icp, sec=round(kf.sec, 2),
                               registered_error=pose_error(kf.T_reg, kf.T_true))
        self.publish(map=self.mapper.snapshot(), step="1. SAM 3: segmenting uprights and beams", t_step=time.time())

        # 1-2. SAM 3 and GPT
        if not self.frontend.ready:
            self.publish(step="stopped", error=f"front end {self.frontend.status}")
            return
        parts, masks = None, None
        for ev in self.frontend.run(n, rgb=str(out / "rgb.png"), bay=o["number"], out=str(out), **self.fe_opts):
            if ev["event"] == "sam":
                annotated = np.asarray(Image.open(ev["annotated"]).convert("RGB"))
                z = np.load(ev["masks"])
                parts, masks = ev["parts"], {str(t): m for t, m in zip(z["tags"], z["masks"])}
                res["sam"] = dict(parts=parts, sec=ev["sec"])
                self.publish(sam=dict(img=annotated, parts=parts, sec=ev["sec"]),
                             step="2. GPT: waiting for the answer", t_step=time.time())
            elif ev["event"] == "gpt_request":
                self.publish(gpt=dict(prompt=ev["prompt"], model=ev["model"], effort=ev["effort"], t0=time.time()))
            elif ev["event"] == "gpt":
                g = dict(self.state["gpt"] or {}, answer=ev["answer"], text=ev["text"], logprob=ev["logprob"],
                         sec=ev["sec"])
                picks = {f: (None if ev["answer"][f] is None else (ev["answer"][f], masks[ev["answer"][f]]))
                         for f in FIELDS}
                img = picks_image(rgb, picks)
                Image.fromarray(img).save(out / "picks.png")
                res["gpt"] = dict(answer=ev["answer"], logprob=ev["logprob"], sec=ev["sec"], model=g["model"])
                self.publish(gpt=g, picks=img, step="3. 3D bay box: fitting the front plane", t_step=time.time())
            else:
                res["error"] = f"{ev['stage']}: {ev['message']}"
                self.publish(step="stopped", error=res["error"])
                self._save(out, res)
                return

        # 3. 3D bay box
        ans = self.state["gpt"]["answer"]
        lp = self.state["gpt"]["logprob"] or {}

        def boundary(f):
            tag = ans[f]
            cls = {p["tag"]: p["cls"] for p in parts}
            return None if tag is None else FrontBoundaryMask(tag, masks[tag], float(lp.get(f) or np.nan),
                                                              is_floor=cls.get(tag) == "floor")
        query = BayCubeQuery(o["number"], [], boundary("left_upright"), boundary("right_upright"),
                             boundary("upper_beam"), boundary("lower_beam"))
        scans = self.mapper.scans()
        pts = np.concatenate([s.points for s in scans])
        t0 = time.time()
        try:
            nrm, off, count, _ = cc.estimate_front_plane(pts, self.K, T_cam, query)
            cube = cc.bay_cube(pts, self.K, T_cam, query, nrm, off, np.array([s.origin for s in scans]))
        except ValueError as e:
            res["error"] = f"3D box: {e}"
            self.publish(box=dict(error=str(e)), step="stopped", error=res["error"])
            self._save(out, res)
            return
        err = cube_errors(cube, o)
        img = box_image(rgb, self.K, T_cam, cube, o)
        Image.fromarray(img).save(out / "box.png")
        res["box"] = dict(lo=cube.lo.tolist(), hi=cube.hi.tolist(), x_axis=cube.x_axis.tolist(),
                          y_axis=cube.y_axis.tolist(), z_axis=cube.z_axis.tolist(), plane_off=float(cube.plane_off),
                          plane_points=int(count), errors_in=err, keyframes=len(scans), sec=round(time.time() - t0, 2))
        self.publish(box=dict(cube=cube, errors=err, img=img, plane_points=int(count), keyframes=len(scans),
                              sec=res["box"]["sec"]), step="4. occupancy grid: tracing the rays", t_step=time.time())

        # 4. occupancy grid
        t0 = time.time()
        grid = cc.occupancy_grid_3d(scans, cube)
        truth = truth_grid(self.objects, cube)
        s = grid_scores(grid, truth)
        panel = bay_panel(grid, truth, cube)
        Image.fromarray(panel).save(out / "grid.png")
        np.save(out / "grid.npy", grid)
        res["grid"] = dict(scores=s, keyframes=len(scans), sec=round(time.time() - t0, 2))
        self.publish(grid=dict(grid=grid, truth=truth, cube=cube, scores=s, img=panel, keyframes=len(scans),
                               sec=res["grid"]["sec"]), step="done")
        self._save(out, res)

    @staticmethod
    def _save(out, res):
        (out / "result.json").write_text(json.dumps(res, indent=1, default=float))


# ---------------------------------------------------------------- the live app (inside the generator process)
def run(opts, *, app, stage, robot, lidar, lidar_sensor, T_world_lidar, robot_xy, robot_yaw_deg, scene, face_x, out,
        cam, cam_sensor, cam_updates, K, cam_pose):
    """cam_pose(base_xy, yaw) -> (wxyz quaternion for the camera prim, (4, 4) OpenCV camera pose in the world);
    cam_updates(on) switches the robot camera's rendering on / off (off while driving: it is only read on P)."""
    import carb.input
    import omni.appwindow
    import omni.kit.app
    import omni.ui as ui
    from PIL import Image
    from pxr import Gf, UsdGeom
    from isaacsim.sensors.experimental.rtx import parse_generic_model_output_data
    omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.util.debug_draw", True)
    from isaacsim.util.debug_draw import _debug_draw
    import matplotlib
    heights = (matplotlib.colormaps["cividis"](np.linspace(0, 1, 256))[:, :3]).tolist()
    run_dir = Path(opts["run"])
    K = np.asarray(K, float)

    T_base0 = yaw_T(robot_xy[0], robot_xy[1], np.radians(robot_yaw_deg))
    T_bl = np.linalg.inv(T_base0) @ np.asarray(T_world_lidar)       # base -> LiDAR frame (the scans' frame)
    true = np.array([robot_xy[0], robot_xy[1], np.radians(robot_yaw_deg)])
    rng = np.random.default_rng(opts["seed"])
    odo = Odometry(true, *opts["odom_noise"], opts["odom_drift"], rng)
    lidar_T = lambda pose: yaw_T(*pose) @ T_bl                       # noqa: E731

    def place(pose):
        robot.GetAttribute("xformOp:translate").Set(Gf.Vec3d(float(pose[0]), float(pose[1]), 0.0))
        robot.GetAttribute("xformOp:rotateZ").Set(float(np.degrees(pose[2])))
        pos = [pose[0] + 0.05 * np.cos(pose[2]), pose[1] + 0.05 * np.sin(pose[2]), float(T_world_lidar[2][3])]
        lidar.set_world_poses(positions=[[float(v) for v in pos]],
                              orientations=[[float(np.cos(pose[2] / 2)), 0.0, 0.0, float(np.sin(pose[2] / 2))]])

    def capture_rgb(pose):
        """The robot camera's image at the base pose, and the camera's true pose. The debug-draw overlays render into
        every camera, so they are cleared while the image is taken (the caller redraws them)."""
        q, T_cam = cam_pose(pose[:2], pose[2])
        cam.set_world_poses(positions=[T_cam[:3, 3].tolist()], orientations=[q])
        draw.clear_points()
        draw.clear_lines()
        cam_updates(True)
        for _ in range(CAM_SETTLE_FRAMES):
            app.update()
        img, _ = cam_sensor.get_data("rgb")
        cam_updates(False)
        return img.numpy()[..., :3].copy(), T_cam

    openings = openings_of(scene, face_x)
    asked = scene["asked_levels"][0]
    sel = next(k for k, o in enumerate(openings) if (o["bay"], o["level"]) == tuple(asked))
    mapper = Mapper(true[:2])
    frontend = FrontendClient(Path(opts["frontend_port_file"])) if opts.get("frontend_port_file") else None
    if frontend is None:
        class _Off:
            ready, status = False, "off (--no_frontend)"
        frontend = _Off()
    worker = PipelineThread(mapper, frontend, openings, scene["objects"], K, run_dir,
                            dict(model=opts["model"], effort=opts["effort"], detail=opts["detail"]))
    worker.start()

    # keyboard
    KI = carb.input.KeyboardInput
    held, pressed = set(), []

    def on_key(e, *_):
        if e.type == carb.input.KeyboardEventType.KEY_PRESS:
            held.add(e.input)
            pressed.append(e.input)
        elif e.type == carb.input.KeyboardEventType.KEY_RELEASE:
            held.discard(e.input)
        return True
    inp = carb.input.acquire_input_interface()
    key_sub = inp.subscribe_to_keyboard_events(omni.appwindow.get_default_app_window().get_keyboard(), on_key)
    down = lambda *names: any(getattr(KI, n) in held for n in names)  # noqa: E731

    # chase camera
    from omni.kit.viewport.utility import get_active_viewport
    viewport = get_active_viewport()
    free_cam = viewport.camera_path if viewport else None
    chase = UsdGeom.Camera.Define(stage, "/World/ChaseCam")
    chase.CreateFocalLengthAttr(16.0)
    chase.CreateHorizontalApertureAttr(36.0)
    chase.CreateVerticalApertureAttr(24.0)
    chase.CreateClippingRangeAttr(Gf.Vec2f(0.05, 500.0))
    chase_op = UsdGeom.Xformable(chase).AddTransformOp()

    def place_chase(pose):
        f = np.array([np.cos(pose[2]), np.sin(pose[2]), 0.0])
        eye = np.array([pose[0], pose[1], 0.0]) - 2.2 * f + [0, 0, 3.4]
        tgt = np.array([pose[0], pose[1], 0.0]) + 2.5 * f + [0, 0, 0.6]
        fw = (tgt - eye) / np.linalg.norm(tgt - eye)
        r = np.cross(fw, [0, 0, 1.0]); r /= np.linalg.norm(r)
        u = np.cross(r, fw)
        chase_op.Set(Gf.Matrix4d(*r, 0, *u, 0, *(-fw), 0, *eye, 1))
    chase_on = viewport is not None
    place_chase(true)
    if chase_on:
        viewport.camera_path = "/World/ChaseCam"

    # window: status, one section per pipeline step, the floor map
    win = ui.Window("Pipeline", width=900, height=1200)
    prov = {k: ui.ByteImageProvider() for k in ("sam", "picks", "box", "grid", "map")}
    lbl = {}

    def image(key, h):
        return ui.ImageWithProvider(prov[key], height=ui.Pixel(h), fill_policy=ui.IwpFillPolicy.IWP_PRESERVE_ASPECT_FIT)

    def text(key, **kw):
        lbl[key] = ui.Label("", word_wrap=True, height=0, **kw)
        return lbl[key]
    with win.frame:
        with ui.ScrollingFrame():
            with ui.VStack(spacing=6, height=0):
                text("status")
                text("query", style={"font_size": 18, "color": 0xFF00D7FF})
                with ui.CollapsableFrame("1. SAM 3 masks  |  2. GPT picks", height=0):
                    with ui.VStack(spacing=4, height=0):
                        with ui.HStack(spacing=6, height=0):
                            image("sam", 330)
                            image("picks", 330)
                        with ui.HStack(spacing=6, height=0):
                            text("sam")
                            text("picks")
                with ui.CollapsableFrame("2. GPT prompt and answer", height=0):
                    with ui.VStack(spacing=4, height=0):
                        text("gpt_prompt", style={"color": 0xFFBBBBBB})
                        text("gpt", style={"font_size": 16})
                with ui.CollapsableFrame("3. 3D bay box (yellow: estimated, thick on the aisle side; white: true "
                                         "opening)", height=0):
                    with ui.HStack(spacing=6, height=0):
                        image("box", 330)
                        text("box")
                with ui.CollapsableFrame("4. Occupancy grid (estimated | truth; UNKNOWN grey, FREE white, OCCUPIED "
                                         "black; top down, front plane red dots at the bottom)", height=0):
                    with ui.VStack(spacing=4, height=0):
                        image("grid", 240)
                        text("grid")
                with ui.CollapsableFrame("LiDAR floor map (x right, y up; paths: true blue, odometry only red, "
                                         "registered green)", height=0):
                    image("map", 420)
                ui.Label("W/S or Up/Down drive (Shift 3x), A/D or Left/Right turn, [ ] bay to ask about, P run the "
                         "pipeline, R registration, K odometry kick, L live scan, V camera, Esc save and quit. "
                         "Click the viewport first for keyboard focus.", word_wrap=True, height=0)
    app_window = omni.appwindow.get_default_app_window()
    if hasattr(app_window, "maximize_window"):
        app_window.maximize_window()
    for _ in range(60):                                              # docking works once both windows are drawn
        app.update()
        vp_win = ui.Workspace.get_window("Viewport")
        if vp_win is not None and not win.docked:
            win.dock_in(vp_win, ui.DockPosition.RIGHT, 0.6)
        if win.docked:
            break
    else:
        print("teleop: could not dock the Pipeline window next to the Viewport", flush=True)

    def set_image(key, img):
        img = rgba(img)
        prov[key].set_data_array(img, [img.shape[1], img.shape[0]])

    blank = np.full((96, 128, 3), 60, np.uint8)
    for k in ("sam", "picks", "box", "grid"):
        set_image(k, blank)

    draw = _debug_draw.acquire_debug_draw_interface()
    as_tuples = lambda a: list(map(tuple, np.asarray(a, float).tolist()))   # noqa: E731
    cache = {}

    def map_lists(snap):
        """Debug-draw argument lists of a map snapshot, built once (the conversion is the slow part of drawing)."""
        if cache.get("snap") is not snap:
            m = snap["map_draw"]
            ci = np.clip((m[:, 2] / 4.0 * 255).astype(int), 0, 255)
            lists = [(as_tuples(m), [(*heights[c], 0.9) for c in ci], [3.0] * len(m))]
            for pts, c in ((snap["last_prior"], (1.0, 0.15, 0.15, 1.0)), (snap["last_reg"], (0.1, 1.0, 0.25, 1.0))):
                lists.append((as_tuples(pts), [c] * len(pts), [5.0] * len(pts)))
            cache.update(snap=snap, lists=lists)
        return cache["lists"]

    def draw_points(snap, grid, live, flash):
        """flash: also the newest keyframe at its odometry prior (red) and registered pose (green)."""
        draw.clear_points()
        if snap is not None:
            for args_ in map_lists(snap)[:3 if flash else 1]:
                draw.draw_points(*args_)
        if grid is not None:
            g, cube = grid["grid"][::2, ::2], grid["cube"]
            ii, jj = np.nonzero(g != cc.UNKNOWN)
            if len(ii):
                w = to_world(cube, cube.lo[0] + (2 * ii + 0.5) * cc.GRID_CELL_M,
                             cube.lo[1] + (2 * jj + 0.5) * cc.GRID_CELL_M, cube.lo[2] - cc.SUPPORT_CLEARANCE + 0.02)
                draw.draw_points(as_tuples(w), [(0.25, 0.65, 1.0, 1.0) if v == cc.FREE else (1.0, 0.0, 1.0, 1.0)
                                                for v in g[ii, jj]], [5.0] * len(w))
        if live is not None and len(live):
            draw.draw_points(as_tuples(live), [(1.0, 1.0, 1.0, 1.0)] * len(live), [3.0] * len(live))

    def draw_lines(snap, box, T_est, T_odom_now, T_true_now):
        draw.clear_lines()
        starts, ends, colors, widths = [], [], [], []

        def seg(a, b, c, w):
            starts.append(tuple(map(float, a))); ends.append(tuple(map(float, b))); colors.append(c); widths.append(w)
        z = 0.05
        if snap is not None:
            for key, now, c in (("T_true", T_true_now, C_TRUE), ("T_odom", T_odom_now, C_ODOM), ("T_reg", T_est, C_REG)):
                P = np.vstack([snap[key][:, :3, 3], now[:3, 3]]).astype(float)
                P[:, 2] = z
                for a, b in zip(P[:-1], P[1:]):
                    seg(a, b, (*(np.array(c) / 255), 1.0), 3.0)
        if box is not None and "cube" in box:
            C, edges, front = cube_edges(box["cube"])
            for a, b in edges:
                seg(C[a], C[b], (1.0, 0.85, 0.0, 1.0), 5.0 if (a, b) in front else 2.0)
            o = openings[state["opening"]]
            ya, yb = o["clear_y"]
            F = to_world(o["cube"], np.array([ya, yb, yb, ya]), 0.0, np.array([o["support_z"]] * 2 + [o["top_z"]] * 2))
            for a in range(4):
                seg(F[a], F[(a + 1) % 4], (1.0, 1.0, 1.0, 1.0), 2.0)
        tip = T_est[:3, 3] + 0.8 * T_est[:3, 0]
        seg([*T_est[:2, 3], z + 0.02], [*tip[:2], z + 0.02], (*(np.array(C_REG) / 255), 1.0), 6.0)
        draw.draw_lines(starts, ends, colors, widths)

    # LiDAR polling
    last_sig = [None]

    def poll_scan():
        raw, _ = lidar_sensor.get_data("generic-model-output")
        if raw is None:
            return None
        g = parse_generic_model_output_data(raw)
        if g.numElements == 0 or not g.scanComplete:
            return None
        sig = (g.numElements, np.asarray(g.z)[:64].tobytes())
        if sig == last_sig[0]:
            return None
        last_sig[0] = sig
        az, el, r = np.radians(np.asarray(g.x)), np.radians(np.asarray(g.y)), np.asarray(g.z)
        pts = np.stack([r * np.cos(el) * np.cos(az), r * np.cos(el) * np.sin(az), r * np.sin(el)], 1)
        body = (np.hypot(pts[:, 0], pts[:, 1]) < ROBOT_R) & (pts[:, 2] < ROBOT_DZ)
        return pts[(r >= 0.5) & ~body].astype(np.float32)

    def show_state(st, shown):
        """Push the parts of the pipeline state that changed into the window."""
        def changed(k):
            if shown.get(k) is st.get(k):
                return False
            shown[k] = st.get(k)
            return True
        if changed("sam"):
            s = st.get("sam")
            set_image("sam", s["img"] if s else blank)
            lbl["sam"].text = (f"SAM 3 ({s['sec']:.1f} s): " + ", ".join(f"{p['tag']} {p['score']:.2f}" for p in s["parts"])
                               if s else "")
        if changed("picks"):
            set_image("picks", st["picks"] if st.get("picks") is not None else blank)
            g = st.get("gpt")
            lbl["picks"].text = ("  ".join(f"{f.replace('_', ' ')}: {g['answer'][f]}" for f in FIELDS)
                                 if g and "answer" in g else "")
        if changed("box"):
            b = st.get("box")
            if b is None:
                set_image("box", blank)
                lbl["box"].text = ""
            elif "error" in b:
                lbl["box"].text = f"3D box failed: {b['error']}"
            else:
                set_image("box", b["img"])
                e, c = b["errors"], b["cube"]
                lbl["box"].text = (f"{b['keyframes']} keyframes, {b['plane_points']:,} LiDAR points on the beams "
                                   f"({b['sec']:.1f} s)\n\nbox {100 * (c.hi[0] - c.lo[0]):.0f} x "
                                   f"{100 * (c.hi[1] - c.lo[1]):.0f} x {100 * (c.hi[2] - c.lo[2]):.0f} cm "
                                   f"(along x into x up)\n\nerror vs the true opening:\n"
                                   f"  left   {e['left_in']:+.2f} in\n  right  {e['right_in']:+.2f} in\n"
                                   f"  bottom {e['bottom_in']:+.2f} in\n  top    {e['top_in']:+.2f} in\n"
                                   f"(+ = towards +y / up)")
        if changed("grid"):
            g = st.get("grid")
            set_image("grid", g["img"] if g else blank)
            if g:
                s = g["scores"]
                lbl["grid"].text = (f"{g['keyframes']} keyframes ({g['sec']:.1f} s)  |  truly free seen FREE "
                                    f"{100 * s['free_seen']:.0f}%  |  FREE precision {100 * s['free_precision']:.1f}%"
                                    f"  |  load cells marked FREE {100 * s['load_as_free']:.1f}%  |  load cells seen "
                                    f"OCCUPIED {100 * s['load_seen']:.0f}%")
            else:
                lbl["grid"].text = ""

    register, live_on = not opts["no_register"], True
    still, moved_since_scan, p_pending = 0, False, False
    vmax, wmax = opts["speed"][0], np.radians(opts["speed"][1])
    snap, snap_drawn, live, live_t, live_drawn, last_ui, last_map = None, None, None, 0.0, 0.0, 0.0, 0.0
    snap_t, flash_drawn, grid_drawn, state, shown, note = -1e9, False, None, worker.state, {}, ""
    t_prev, quit_ = time.time(), False
    script, t_script, seg_k, p_done = opts.get("autodrive"), None, 0, set()
    cam_updates(False)
    print("teleop: click the viewport, then drive with W/A/S/D; P runs the pipeline; Esc saves and quits", flush=True)

    while app.is_running() and not quit_:
        now = time.time()
        dt, t_prev = min(now - t_prev, 0.1), now
        boost = 3.0 if down("LEFT_SHIFT", "RIGHT_SHIFT") else 1.0
        v = vmax * boost * (down("W", "UP") - down("S", "DOWN"))
        w = wmax * boost * (down("A", "LEFT") - down("D", "RIGHT"))
        if script:
            t_script = t_script + dt if t_script is not None else 0.0
            ends = np.cumsum([0.0 if s == "P" else s[2] for s in script])
            k = int(np.searchsorted(ends, t_script, side="right"))
            if k != seg_k and viewport is not None:                     # a capture at the end of each segment
                from omni.kit.viewport.utility import capture_viewport_to_file
                capture_viewport_to_file(viewport, str(run_dir / f"autodrive_{seg_k:02d}.png"))
                seg_k = k
            for j in range(k):
                if script[j] == "P" and j not in p_done:
                    p_done.add(j)
                    pressed.append("script P")
            if k >= len(script):
                quit_ = True
                v = w = 0.0
            elif script[k] != "P":
                v, w = script[k][0], np.radians(script[k][1])
        for key in pressed:
            if key == KI.ESCAPE:
                quit_ = True
            elif key in (KI.P, "script P"):
                print(f"teleop: P ({'script' if isinstance(key, str) else 'keyboard'})", flush=True)
                if worker.busy or worker.jobs.qsize():
                    note = "P ignored: the pipeline is still running"
                else:
                    p_pending, still, note = True, 0, ""
            elif key in (KI.LEFT_BRACKET, KI.RIGHT_BRACKET):
                sel = (sel + (1 if key == KI.RIGHT_BRACKET else -1)) % len(openings)
            elif key == KI.R:
                register = not register
            elif key == KI.K:
                odo.kick()
            elif key == KI.L:
                live_on, live = not live_on, None
                snap_drawn = None
            elif key == KI.V and viewport is not None:
                chase_on = not chase_on
                viewport.camera_path = "/World/ChaseCam" if chase_on else free_cam
        pressed.clear()

        if v or w:
            true = Odometry.integrate(true, v * dt, 0.0, w * dt)
            odo.step(v * dt, w * dt)
            place(true)
            moved_since_scan, still = True, 0
        if chase_on:
            place_chase(true)
        app.update()

        T_true_now, T_odom_now = lidar_T(true), lidar_T(odo.pose)
        state = worker.state
        if state.get("map") is not None and state["map"] is not snap:
            snap, snap_t = state["map"], now
        if snap is not None:
            k_ = snap["last"]
            T_est = k_.T_reg @ np.linalg.inv(k_.T_odom) @ T_odom_now
        else:
            T_est = T_odom_now

        pts = poll_scan()
        if pts is not None:
            still = 0 if moved_since_scan else still + 1
            moved_since_scan = False
            if p_pending and still >= 2:                             # a clean scan from a standstill
                p_pending = False
                rgb, T_cam_true = capture_rgb(true)
                snap_drawn, last_ui = None, 0.0                       # redraw the overlays
                worker.jobs.put(dict(points=pts, T_true=T_true_now, T_odom=T_odom_now, register=register, rgb=rgb,
                                     T_lidar_cam=np.linalg.inv(T_true_now) @ T_cam_true, sel=sel))
            if live_on and now - live_t > 1.0:
                live, live_t = apply(T_est, voxel_thin(pts, DRAW_VOXEL)), now

        show_state(state, shown)
        flash = snap is not None and now - snap_t < FLASH_S
        grid = state.get("grid")
        if snap is not snap_drawn or (live is not None and live_t > live_drawn) or flash != flash_drawn \
                or grid is not grid_drawn:
            draw_points(snap, grid, live if live_on else None, flash)
            snap_drawn, live_drawn, flash_drawn, grid_drawn = snap, live_t, flash, grid
        if now - last_ui > 0.25:
            last_ui = now
            draw_lines(snap, state.get("box"), T_est, T_odom_now, T_true_now)
            e_odo, e_est = pose_error(T_odom_now, T_true_now), pose_error(T_est, T_true_now)
            lines = [f"Keyframes {snap['n'] if snap else 0}  |  registration {'ON' if register else 'OFF'}  |  map "
                     f"{snap['map_points'] if snap else 0:,} points  |  front end (SAM 3 + {opts['model']}): "
                     f"{frontend.status}",
                     f"Pose error now: odometry only {100 * e_odo[0]:.1f} cm {e_odo[1]:+.2f} deg  |  "
                     f"registered {100 * e_est[0]:.1f} cm {e_est[1]:+.2f} deg"
                     + ("  |  moving" if v or w else "  |  stopped")]
            if snap is not None:
                k_ = snap["last"]
                ek = pose_error(k_.T_reg, k_.T_true)
                lines.append(f"Last keyframe ICP: corrected {100 * k_.icp['correction_m']:.1f} cm "
                             f"{k_.icp['correction_deg']:+.2f} deg, {k_.icp['matched']:,} matches, median residual "
                             f"{100 * k_.icp['median_residual_m']:.1f} cm, error after {100 * ek[0]:.1f} cm "
                             f"{ek[1]:+.2f} deg ({k_.sec:.1f} s)" if k_.icp else
                             f"Last keyframe at {'the map origin (first keyframe)' if snap['n'] == 1 else 'its odometry pose'}"
                             f" (error {100 * ek[0]:.1f} cm {ek[1]:+.2f} deg)")
            if p_pending:
                lines.append("PIPELINE: waiting for the robot to stand still for two LiDAR scans ...")
            elif worker.busy or worker.jobs.qsize():
                el = now - state.get("t_step", now)
                lines.append(f"PIPELINE run {state.get('run')} (bay {state.get('bay')}): {state['step']} ({el:.0f} s)")
            elif state.get("step") not in (None, "idle"):
                lines.append(f"PIPELINE run {state.get('run')} (bay {state.get('bay')}): {state['step']}"
                             + (f"  |  {state['error']}" if state.get("error") else ""))
            if note:
                lines.append(note)
            lbl["status"].text = "\n".join(lines)
            lbl["query"].text = (f"Query: bay {openings[sel]['number']}  ({openings[sel]['name']}; [ ] to change)  "
                                 "-  press P to run the pipeline")
            g = state.get("gpt")
            if g is None:
                lbl["gpt_prompt"].text = lbl["gpt"].text = ""
            else:
                lbl["gpt_prompt"].text = g["prompt"]
                if "answer" in g:
                    lp = " ".join(f"{f}={v:.3f}" for f, v in (g["logprob"] or {}).items() if v is not None)
                    lbl["gpt"].text = (f"{g['model']} (reasoning effort {g['effort']}) answered in {g['sec']:.1f} s:\n"
                                       f"{g['text']}" + (f"\nmean token log-probabilities: {lp}" if lp else ""))
                elif state.get("step", "").startswith("2."):
                    lbl["gpt"].text = f"waiting for {g['model']} (reasoning effort {g['effort']}) ... {now - g['t0']:.0f} s"
        if now - last_map > 0.5:
            last_map = now
            paths, markers = [], [(T_true_now[:2, 3], yaw_of(T_true_now), C_TRUE), (T_est[:2, 3], yaw_of(T_est), C_REG)]
            if snap is not None:
                for key, nowT, c in (("T_true", T_true_now, C_TRUE), ("T_odom", T_odom_now, C_ODOM), ("T_reg", T_est, C_REG)):
                    paths.append((np.vstack([snap[key][:, :2, 3], nowT[:2, 3]]), c))
            o = openings[sel]
            segment = to_world(o["cube"], np.array(o["clear_y"]), 0.0, 0.0)[:, :2]
            set_image("map", map_panel(snap["logodds"] if snap else mapper.logodds, mapper.occ_origin, paths, markers,
                                       segment))

    # ---- save
    print("teleop: finishing the pipeline in progress and saving ...", flush=True)
    worker.jobs.put(None)
    worker.join(timeout=300)
    key_sub = None                                                   # noqa: F841  (unsubscribe)
    kfs = mapper.keyframes
    if kfs:
        np.savez_compressed(
            run_dir / "teleop_session.npz",
            points=np.concatenate([k.points for k in kfs]),
            scan=np.concatenate([np.full(len(k.points), i, np.int32) for i, k in enumerate(kfs)]),
            T_true=np.stack([k.T_true for k in kfs]), T_odom=np.stack([k.T_odom for k in kfs]),
            T_prior=np.stack([k.T_prior for k in kfs]), T_reg=np.stack([k.T_reg for k in kfs]))
        summary = dict(
            options=opts, keyframes=[
                dict(registered=k.registered, icp=k.icp, sec=round(k.sec, 3),
                     odometry_error=pose_error(k.T_odom, k.T_true), prior_error=pose_error(k.T_prior, k.T_true),
                     registered_error=pose_error(k.T_reg, k.T_true)) for k in kfs],
            pipeline_runs=worker.runs)
        (run_dir / "teleop_session.json").write_text(json.dumps(summary, indent=1, default=float))
        Image.fromarray(map_panel(
            mapper.logodds, mapper.occ_origin,
            [(np.stack([k.T_true[:2, 3] for k in kfs]), C_TRUE), (np.stack([k.T_odom[:2, 3] for k in kfs]), C_ODOM),
             (np.stack([k.T_reg[:2, 3] for k in kfs]), C_REG)], [])).save(run_dir / "teleop_map.png")
        print(f"teleop: {len(kfs)} keyframes, {len(worker.runs)} pipeline runs saved to {run_dir}", flush=True)
    draw.clear_points()
    draw.clear_lines()


# ---------------------------------------------------------------- launcher
def generator_args(dataset: Path) -> list[str]:
    """The dataset's generator options (last command in its generation.log), minus the batch / output options."""
    line = [l for l in (dataset / "generation.log").read_text().splitlines() if l.startswith("#")][-1]
    toks = shlex.split(line)
    toks = toks[next(k for k, t in enumerate(toks) if t.endswith("sim_firecode_racks.py")) + 1:]
    out, k = [], 0
    while k < len(toks):
        if toks[k] in GEN_DROP:
            k += 1 + GEN_DROP[toks[k]]
        else:
            out.append(toks[k])
            k += 1
    return out


def dl_python() -> str:
    """The dl conda env's python (SAM 3 + OpenAI client)."""
    try:
        return subprocess.check_output(["conda", "run", "-n", "dl", "python", "-c", "import sys; print(sys.executable)"],
                                       text=True).strip().splitlines()[-1]
    except (OSError, subprocess.CalledProcessError):
        return str(Path.home() / "anaconda3" / "envs" / "dl" / "bin" / "python")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, default=PROJECT / "isaac_sim_scenes" / "firecode_rack_scenes_hard_sweep")
    ap.add_argument("--scene", type=int, default=0)
    ap.add_argument("--model", default="gpt-6.1-terra", help="VLM for step 2 (main.py's default)")
    ap.add_argument("--effort", default="high", help="VLM reasoning effort")
    ap.add_argument("--detail", default="original", help="VLM image detail")
    ap.add_argument("--odom_noise", nargs=2, type=float, default=[0.02, 0.5], metavar=("XY_M", "YAW_DEG"),
                    help="random odometry error per sqrt(m) driven")
    ap.add_argument("--odom_drift", type=float, default=0.5, help="systematic odometry yaw drift (deg per m driven)")
    ap.add_argument("--speed", nargs=2, type=float, default=[0.6, 30.0], metavar=("M_S", "DEG_S"))
    ap.add_argument("--no_register", action="store_true", help="start with registration off")
    ap.add_argument("--no_frontend", action="store_true", help="do not start SAM 3 / GPT (P then stops after step 0)")
    ap.add_argument("--frontend_python", default=None, help="python of the dl env (default: found with conda)")
    ap.add_argument("--seed", type=int, default=0, help="odometry noise seed")
    ap.add_argument("--autodrive", nargs="+", metavar="V,W,SEC|P",
                    help="drive a script instead of the keyboard, then save and quit: segments of forward speed (m/s), "
                         "yaw rate (deg/s) and duration (s), or P to press P, e.g. 0,0,30 P 0,0,40 0.5,0,2 P 0,0,40")
    ap.add_argument("--run", help="run folder (default results/<ts>_teleop)")
    a = ap.parse_args()
    from run_dir import new_run
    run = new_run("teleop", [__file__, HERE / "sim_firecode_racks.py", PROJECT / "lidar_backend" / "scan_fusion.py",
                             PROJECT / "lidar_backend" / "clearance_check.py",
                             PROJECT / "vlm_frontend" / "frontend_server.py", PROJECT / "vlm_frontend" / "main.py"], a.run)
    server, port_file = None, None
    if not a.no_frontend:
        port_file = run / "frontend.port"
        port_file.unlink(missing_ok=True)
        log = open(run / "frontend_server.log", "w")
        server = subprocess.Popen([a.frontend_python or dl_python(), str(PROJECT / "vlm_frontend" / "frontend_server.py"),
                                   "--port_file", str(port_file)], stdout=log, stderr=subprocess.STDOUT, cwd=PROJECT)
    script = [s if s.upper() == "P" else [float(x) for x in s.split(",")] for s in a.autodrive] if a.autodrive else None
    opts = dict(odom_noise=a.odom_noise, odom_drift=a.odom_drift, speed=a.speed, no_register=a.no_register,
                seed=a.seed, run=str(run), model=a.model, effort=a.effort, detail=a.detail,
                frontend_port_file=str(port_file) if port_file else None,
                autodrive=[s.upper() if isinstance(s, str) else s for s in script] if script else None)
    dataset = a.dataset.resolve()
    cmd = [sys.executable, str(HERE / "sim_firecode_racks.py"), *generator_args(dataset), "--scene", str(a.scene),
           "--out", str(run / dataset.name), "--live", json.dumps(opts)]
    print(" ".join(shlex.quote(c) for c in cmd), flush=True)
    try:
        code = subprocess.run(cmd, cwd=HERE).returncode
    finally:
        if server is not None:
            server.terminate()
            server.wait(timeout=30)
    sys.exit(code)


if __name__ == "__main__":
    main()
