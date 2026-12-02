"""Estimate a pallet's top surface from LiDAR, given oracle points on its free surface.

Steps (one function each):
  0. oracle_seeds     pixels on the empty part of one pallet's deck, visible to the camera (made from ground truth;
                      stands in for a perfect pointing model)
  1. seed_neighbours  for each seed pixel, the LiDAR points that project near it (front-most surface only)
  2. ransac_plane     RANSAC over those points -> the plane the seeds are on
  3. grow_surface     all LiDAR points on that plane that are connected to the seeds (separates neighbouring pallets
                      that share the same deck height)
  4. refit            least-squares plane through the final surface points
  5. evaluate         compare with the truth (deck height, which objects the points belong to, deck coverage)
  6. objects_on_surface + fit_rectangle
                      smallest rectangle (any orientation), seen from above, around the surface points plus the
                      boxes standing on it (the pallet's footprint is the deck and everything on it)
  7. side_evidence    for each of the 4 sides: what the LiDAR sees just beyond it ->
                        "edge":    points below the deck (floor, the pallet's side faces): the deck really ends.
                                   The true edge lies between the last deck point and the first lower point.
                        "blocked": something stands there (a box) before any lower point: the deck may go on under it
                        "unknown": no LiDAR points beyond (shadow, out of view)
  8. evaluate_boundary  compare the sides and the rectangle with the true pallet

Ground truth (scene.json, lidar_labels.npy) is used only in steps 0, 5 and 8.
The rectangle is fitted in world x-y, which assumes the deck is roughly horizontal (true here: tilt < 3 deg).
usage (from the project root): python3 lidar_backend/surface_ransac.py blender_scenes/pallet_multi_scenes/scene_000 [more scenes...]
writes a new run folder results/<date_time>_surface_ransac/ (command.txt, surface_ransac_results.json, and per scene
<dataset>/<scene>/surface_ransac_p<k>.png); --run DIR writes into DIR instead
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, for run_dir.py
from run_dir import new_run, scene_out

PLANE_TOL = 0.015      # m: a point is on the plane if within this distance (LiDAR noise 1 cm; slat-gap drop 2.2 cm)
SEED_RADIUS_PX = 12    # px: LiDAR points this close to a seed pixel belong to that seed
FRONT_BAND = 0.3       # m: keep only points within this depth of the nearest one (the surface the camera sees)
LINK_DIST = 0.15       # m: two surface points are connected if closer than this (LiDAR rings are ~8-12 cm apart)
MIN_SEED_POINTS = 10   # fewer LiDAR points near the seeds than this -> report "not enough LiDAR support" (any 3
                       # points define a plane, so RANSAC on a handful of points returns nonsense)
DROP = 0.05            # m: a point this far below the deck plane is "lower" (floor, pallet side) - more than the
                       # 2.2 cm drop to the stringers seen through slat gaps
OBSTACLE_H = 0.04      # m: a point this far above the deck plane is an object standing there (4x the LiDAR noise)
TOUCH_MAX_H = 0.5      # m: an object touches the deck through points at most this high (boxes are <= 0.35 m)
LOOK_OUT = 1.0         # m: how far beyond each side to look for evidence
EDGE_TIGHT = 0.06      # m: an edge whose last-deck-point to first-lower-point gap is below this counts as "located"
END_MARGIN = 0.05      # m: ignore this much at each end of a side when collecting evidence (corners belong to 2 sides)
K_EVIDENCE = 3         # use the 3rd-nearest lower/upper point beyond a side, so a single stray point can't decide
EDGE_TOL = 0.02        # m: scoring slack - LiDAR noise and slat side faces put deck points up to ~2 cm past the edge


# ---------------------------------------------------------------------------------------------- geometry helpers
def to_camera(T_wc, K, P):
    """World points -> pixel coordinates (u, v) and depth along the camera axis."""
    Pc = (P - T_wc[:3, 3]) @ T_wc[:3, :3]                  # world -> camera frame (OpenCV: x right, y down, z fwd)
    uv = Pc[:, :2] / Pc[:, 2:3] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    return uv, Pc[:, 2]


def rot2(yaw):
    return np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])


def ray_hits_box(o, d, box, yaw):
    """Distance along the ray o + t*d to a box rotated by yaw about z, or None (slab test in the box frame)."""
    R = rot2(-yaw)
    c = np.array(box["center"]); h = np.array(box["size"]) / 2
    o_b = np.r_[R @ (o[:2] - c[:2]), o[2] - c[2]]
    d_b = np.r_[R @ d[:2], d[2]]
    with np.errstate(divide="ignore"):
        t1, t2 = (-h - o_b) / d_b, (h - o_b) / d_b
    t_near, t_far = np.minimum(t1, t2).max(), np.maximum(t1, t2).min()
    return t_near if 0 < t_near <= t_far else None


# ---------------------------------------------------------------------------------------------- 0. oracle seeds
def oracle_seeds(sc, pallet):
    """Up to 5 points per empty slot (centre + 4 points halfway to the corners) on the deck, kept only if the camera
    can see them (no box in the way). Returns pixels (N, 2) and the true 3D points (N, 3)."""
    T, K = np.array(sc["camera"]["T_world_cam"]), np.array(sc["camera"]["K"])
    cam = T[:3, 3]
    all_boxes = [(b, p["yaw"]) for p in sc["pallets"] for b in p["boxes"]]
    w, d, _ = pallet["box_size"]
    R = rot2(pallet["yaw"]); c = np.array(pallet["center"])
    pts = []
    for s in pallet["slots"]:
        if s["filled"]:
            continue
        for dx, dy in [(0, 0), (-w / 4, -d / 4), (w / 4, -d / 4), (-w / 4, d / 4), (w / 4, d / 4)]:
            xy = c + R @ (np.array(s["center"]) + [dx, dy])
            p = np.r_[xy, sc["deck_top_z"]]
            ray = (p - cam) / np.linalg.norm(p - cam)
            dist = np.linalg.norm(p - cam)
            blocked = any((t := ray_hits_box(cam, ray, b, yaw)) is not None and t < dist for b, yaw in all_boxes)
            if not blocked:
                pts.append(p)
    pts = np.array(pts).reshape(-1, 3)
    uv, _ = to_camera(T, K, pts)
    return uv, pts


# ---------------------------------------------------------------------------------------------- 1. seed neighbours
def seed_neighbours(seeds_uv, uv, depth):
    """Indices of LiDAR points near each seed pixel. Because the LiDAR sits 25 cm above the camera, some points that
    project near a seed are actually behind something the camera sees; keep only the front-most ones per seed."""
    tree = cKDTree(uv)
    chosen = set()
    for s in seeds_uv:
        near = np.array(tree.query_ball_point(s, SEED_RADIUS_PX), dtype=int)
        if len(near) == 0:
            continue
        front = near[depth[near] < depth[near].min() + FRONT_BAND]
        chosen.update(front.tolist())
    return np.array(sorted(chosen), dtype=int)


# ---------------------------------------------------------------------------------------------- 2. RANSAC
def ransac_plane(P, iters=300, tol=PLANE_TOL, seed=0):
    """Fit a plane n.x + off = 0 to P: try planes through 3 random points, keep the one with the most inliers."""
    rng = np.random.default_rng(seed)
    best_n, best_off, best_count = None, None, -1
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:                       # the 3 points are (almost) on a line
            continue
        n = n / np.linalg.norm(n)
        off = -n @ a
        count = int((np.abs(P @ n + off) < tol).sum())
        if count > best_count:
            best_n, best_off, best_count = n, off, count
    if best_n[2] < 0:                                      # make the normal point up, so "height above" is positive
        best_n, best_off = -best_n, -best_off
    return best_n, best_off, best_count


# ---------------------------------------------------------------------------------------------- 3. grow surface
def grow_surface(P, n, off, start_idx):
    """All points within PLANE_TOL of the plane that are connected (chains of points < LINK_DIST apart) to one of the
    start points. Other surfaces at the same height (e.g. a neighbouring pallet) are not connected and are left out."""
    on_plane = np.where(np.abs(P @ n + off) < PLANE_TOL)[0]
    pairs = cKDTree(P[on_plane]).query_pairs(LINK_DIST, output_type="ndarray")
    m = len(on_plane)
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(m, m))
    _, comp = connected_components(graph, directed=False)
    start_on_plane = np.isin(on_plane, start_idx)
    keep = np.isin(comp, np.unique(comp[start_on_plane]))
    return on_plane[keep]


# ---------------------------------------------------------------------------------------------- 4. refit
def refit(P):
    """Least-squares plane through P: the normal is the direction of least spread (smallest singular vector)."""
    centre = P.mean(0)
    n = np.linalg.svd(P - centre)[2][-1]
    if n[2] < 0:
        n = -n
    return n, -n @ centre


# ---------------------------------------------------------------------------------------------- 5. evaluate
def evaluate(sc, pallet, P, labels, names, surf, n, off):
    k = pallet["id"]
    deck = sc["deck_top_z"]
    c = np.array(pallet["center"])
    z_at_centre = -(n[0] * c[0] + n[1] * c[1] + off) / n[2]   # plane height above the pallet centre
    tilt = np.degrees(np.arccos(n[2]))

    # what the surface points really are
    kinds = {}
    for name in (names[l] for l in labels[surf]):
        kind = ("this pallet deck" if name.startswith(f"p{k}_slat") else
                "other pallet deck" if "_slat" in name else
                "this pallet other part" if name.startswith(f"p{k}_") else
                "floor" if name == "floor" else "box/other")
        kinds[kind] = kinds.get(kind, 0) + 1
    precision = kinds.get("this pallet deck", 0) / max(len(surf), 1)

    # how much of the deck's top face the surface covers: deck sampled on a 2 cm grid, a sample counts as covered if
    # a surface point lies within 5 cm of it (horizontally); deck under boxes is excluded (nothing can see it)
    L, W = pallet["pallet_length"], pallet["pallet_width"]
    w, d, _ = pallet["box_size"]
    gx, gy = np.meshgrid(np.arange(-L / 2, L / 2, 0.02), np.arange(-W / 2, W / 2, 0.02))
    local = np.c_[gx.ravel(), gy.ravel()]
    under_box = np.zeros(len(local), bool)
    for s in pallet["slots"]:
        if s["filled"]:
            under_box |= (np.abs(local - s["center"]) <= [w / 2, d / 2]).all(1)
    samples = c + local[~under_box] @ rot2(pallet["yaw"]).T
    dist, _ = cKDTree(P[surf, :2]).query(samples) if len(surf) else (np.full(len(samples), np.inf), None)
    coverage = float((dist < 0.05).mean())
    return {"height_err_cm": 100 * (z_at_centre - deck), "tilt_deg": tilt, "n_points": int(len(surf)),
            "precision": precision, "kinds": kinds, "free_deck_coverage": coverage}


# ---------------------------------------------------------------------------------------------- 6. rectangle
def to_rect_frame(xy, theta):
    """World x-y -> coordinates along the rectangle's two axes: a = (cos t, sin t), b = (-sin t, cos t)."""
    return xy @ rot2(theta)


def objects_on_surface(P, n, off, surf):
    """LiDAR points of the objects standing on the surface (the boxes): points above the deck (> OBSTACLE_H) grouped
    into connected clusters (points < LINK_DIST apart); keep the clusters that touch the surface (a point within
    8 cm horizontally of a surface point and at most TOUCH_MAX_H above it). Boxes on other pallets don't touch this
    deck and are left out. The height limit matters indoors: without it a ceiling above the deck (connected to the
    walls and racks) counted as "touching" and the whole room became one object (fixed 2026-11-21)."""
    height = P @ n + off
    above = np.where(height > OBSTACLE_H)[0]
    if len(above) == 0:
        return above
    pairs = cKDTree(P[above]).query_pairs(LINK_DIST, output_type="ndarray")
    m = len(above)
    _, comp = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(m, m)),
                                   directed=False)
    d, _ = cKDTree(P[surf, :2]).query(P[above, :2])
    touching = np.unique(comp[(d < 0.08) & (height[above] <= TOUCH_MAX_H)])
    return above[np.isin(comp, touching)]


def fit_rectangle(xy):
    """Smallest-area rectangle around 2D points: try every orientation in 0.5 deg steps (a rectangle repeats every
    90 deg), take the points' axis-aligned bounding box in that frame, keep the smallest.
    The points are the deck surface plus the boxes standing on it: the visible deck alone is often cut diagonally by
    the boxes' shadow, and the smallest rectangle around a triangle is turned the wrong way.
    Returns theta and the box [[a_min, a_max], [b_min, b_max]] in the rectangle frame."""
    best_area, best = np.inf, None
    for deg in np.arange(0, 90, 0.5):
        ab = to_rect_frame(xy, np.radians(deg))
        lo, hi = ab.min(0), ab.max(0)
        area = (hi - lo).prod()
        if area < best_area:
            best_area, best = area, (np.radians(deg), np.array([[lo[0], hi[0]], [lo[1], hi[1]]]))
    return best


# ---------------------------------------------------------------------------------------------- 7. side evidence
SIDES = [("+a", 0, +1), ("-a", 0, -1), ("+b", 1, +1), ("-b", 1, -1)]   # name, axis, outward direction


def side_evidence(P, n, off, theta, box):
    """For each side of the rectangle, look at the LiDAR points in the strip just beyond it (up to LOOK_OUT, and
    within the side's length minus END_MARGIN at each end, so the neighbouring sides' faces don't leak in) and decide
    what ends the deck there. The k-th nearest point (not the nearest) is used, so one noisy point can't decide."""
    height = P @ n + off                                    # signed height above the deck plane
    ab = to_rect_frame(P[:, :2], theta)
    sides = {}
    for name, axis, sign in SIDES:
        inner = box[axis, 1] if sign > 0 else box[axis, 0]  # the last observed deck point on this side
        other = 1 - axis
        beyond = sign * (ab[:, axis] - inner)               # how far past the side each point is (m)
        in_strip = (beyond > 0) & (beyond < LOOK_OUT) & (ab[:, other] >= box[other, 0] + END_MARGIN) \
                   & (ab[:, other] <= box[other, 1] - END_MARGIN)
        lower = in_strip & (height < -DROP)
        upper = in_strip & (height > OBSTACLE_H)
        first_lower = np.sort(beyond[lower])[K_EVIDENCE - 1] if lower.sum() >= K_EVIDENCE else None
        first_upper = np.sort(beyond[upper])[K_EVIDENCE - 1] if upper.sum() >= K_EVIDENCE else None
        if first_upper is not None and (first_lower is None or first_upper < first_lower):
            status, gap = "blocked", None
        elif first_lower is not None:
            status, gap = ("edge located" if first_lower < EDGE_TIGHT else "edge bracketed"), first_lower
        else:
            status, gap = "unknown", None
        sides[name] = {"status": status, "inner": float(inner), "gap": None if gap is None else float(gap),
                       "lower_idx": np.where(lower)[0], "upper_idx": np.where(upper)[0]}
    return sides


# ---------------------------------------------------------------------------------------------- 8. evaluate boundary
def evaluate_boundary(pallet, theta, box, sides):
    """Orientation error, per-side position error against the true pallet edge, and how well the rectangle
    matches the true pallet (precision: share of the rectangle that is really pallet; recall: share of the pallet
    inside the rectangle)."""
    L, W = pallet["pallet_length"], pallet["pallet_width"]
    c, Rp = np.array(pallet["center"]), rot2(pallet["yaw"])
    corners = c + np.array([[-L, -W], [L, -W], [L, W], [-L, W]]) / 2 @ Rp.T
    ang = (np.degrees(theta - pallet["yaw"]) + 45) % 90 - 45          # orientation error, modulo 90 deg
    ab_true = to_rect_frame(corners, theta)
    for name, axis, sign in SIDES:
        s = sides[name]
        true_pos = sign * (ab_true[:, axis].max() if sign > 0 else ab_true[:, axis].min())
        s["err_cm"] = 100 * (sign * s["inner"] - true_pos)            # < 0: estimate is inside the true edge
        if s["gap"] is not None:                                       # is the true edge between last deck point
            s["truth_in_gap"] = bool(-EDGE_TOL <= -s["err_cm"] / 100 <= s["gap"] + EDGE_TOL)  # and first lower point?

    def inside_true(xy):
        local = (xy - c) @ Rp
        return (np.abs(local) <= [L / 2, W / 2]).all(1)

    def inside_est(xy):
        ab = to_rect_frame(xy, theta)
        return (ab >= box[:, 0]).all(1) & (ab <= box[:, 1]).all(1)

    g = np.arange(0, 1, 0.01)
    true_samples = c + (np.stack(np.meshgrid(g * L - L / 2, g * W - W / 2), -1).reshape(-1, 2)) @ Rp.T
    ga, gb = np.meshgrid(box[0, 0] + g * (box[0, 1] - box[0, 0]), box[1, 0] + g * (box[1, 1] - box[1, 0]))
    est_samples = np.stack([ga.ravel(), gb.ravel()], 1) @ rot2(theta).T
    return {"angle_err_deg": float(ang), "rect_precision": float(inside_true(est_samples).mean()),
            "rect_recall": float(inside_est(true_samples).mean())}


# ---------------------------------------------------------------------------------------------- driver
def load_scene(scene_dir):
    """Scene description, LiDAR points in the world frame, their labels (truth, for scoring only), and their
    projection into the camera image."""
    sc = json.load(open(f"{scene_dir}/scene.json"))
    T_wl = np.array(sc["lidar"]["T_world_lidar"])
    P = np.load(f"{scene_dir}/lidar.npy") @ T_wl[:3, :3].T + T_wl[:3, 3]      # LiDAR frame -> world frame
    labels, names = np.load(f"{scene_dir}/lidar_labels.npy"), sc["lidar"]["label_names"]
    T, K = np.array(sc["camera"]["T_world_cam"]), np.array(sc["camera"]["K"])
    uv, depth = to_camera(T, K, P)
    in_image = (depth > 0.1) & (uv[:, 0] >= 0) & (uv[:, 0] < sc["camera"]["width"]) \
               & (uv[:, 1] >= 0) & (uv[:, 1] < sc["camera"]["height"])
    return sc, P, labels, names, uv, depth, in_image


def estimate_pallet(sc, pallet, P, uv, depth, in_image):
    """Steps 0-4, 6, 7 for one pallet. Returns a dict of everything estimated, or a string saying why there is no
    estimate."""
    seeds_uv, _ = oracle_seeds(sc, pallet)
    if len(seeds_uv) == 0:
        return "no empty slot visible to the camera"
    return estimate_from_seeds(seeds_uv, P, uv, depth, in_image)


def estimate_from_seeds(seeds_uv, P, uv, depth, in_image):
    """Steps 1-4, 6, 7 from any seed pixels (oracle or a pointing model). Returns a dict, or a string saying why
    there is no estimate."""
    seeds_uv = np.asarray(seeds_uv, float).reshape(-1, 2)
    img_idx = np.where(in_image)[0]
    near = img_idx[seed_neighbours(seeds_uv, uv[img_idx], depth[img_idx])]
    if len(near) < MIN_SEED_POINTS:
        return f"only {len(near)} LiDAR points near the seeds -> not enough LiDAR support"
    n0, off0, votes = ransac_plane(P[near])
    surf = grow_surface(P, n0, off0, near)
    n, off = refit(P[surf])
    objs = objects_on_surface(P, n, off, surf)
    theta, box = fit_rectangle(P[np.r_[surf, objs], :2])
    sides = side_evidence(P, n, off, theta, box)
    return {"seeds_uv": seeds_uv, "near": near, "votes": votes, "surf": surf, "n": n, "off": off, "objs": objs,
            "theta": theta, "box": box, "sides": sides}


def run(scene_dir, plot=True, run_folder=None):
    sc, P, labels, names, uv, depth, in_image = load_scene(scene_dir)
    results = []
    for pallet in sc["pallets"]:
        e = estimate_pallet(sc, pallet, P, uv, depth, in_image)
        if isinstance(e, str):
            print(f"{scene_dir} P{pallet['id']} ({sc['difficulty']}): {e}, no estimate")
            continue
        seeds_uv, near, votes, surf, n, off = e["seeds_uv"], e["near"], e["votes"], e["surf"], e["n"], e["off"]
        theta, box, sides = e["theta"], e["box"], e["sides"]
        r = evaluate(sc, pallet, P, labels, names, surf, n, off)
        r.update(evaluate_boundary(pallet, theta, box, sides))
        r["sides"] = {k: {f: v for f, v in s.items() if not f.endswith("_idx")} for k, s in sides.items()}
        r.update(scene=scene_dir, pallet=pallet["id"], difficulty=sc["difficulty"], n_seeds=len(seeds_uv),
                 seed_points=int(len(near)), ransac_inliers=votes)
        results.append(r)
        print(f"{scene_dir} P{pallet['id']} ({sc['difficulty']}): {len(seeds_uv)} seeds -> {len(near)} nearby LiDAR pts, "
              f"RANSAC {votes} agree | surface {r['n_points']} pts, height err {r['height_err_cm']:+.1f} cm, "
              f"tilt {r['tilt_deg']:.1f} deg, {100 * r['precision']:.0f}% on this deck, "
              f"covers {100 * r['free_deck_coverage']:.0f}% of the free deck")
        print(f"    rectangle: angle err {r['angle_err_deg']:+.1f} deg, {100 * r['rect_precision']:.0f}% of it is pallet, "
              f"covers {100 * r['rect_recall']:.0f}% of the pallet | sides: " + "; ".join(
                  f"{k} {s['status']}" + (f" (gap {100 * s['gap']:.0f} cm)" if s["gap"] is not None else "")
                  + f" err {s['err_cm']:+.0f} cm" for k, s in r["sides"].items()))
        if plot:
            draw(scene_dir, scene_out(run_folder, scene_dir), sc, pallet, P, uv, in_image, near, surf, seeds_uv, r,
                 theta, box, sides, n, off)
    return results


def draw(scene_dir, out_dir, sc, pallet, P, uv, in_image, near, surf, seeds_uv, r, theta, box, sides, n, off):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from PIL import Image
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.5))
    a1.imshow(Image.open(f"{scene_dir}/rgb.png"))
    s_img = surf[in_image[surf]]
    a1.scatter(uv[s_img, 0], uv[s_img, 1], s=2, c="lime", label="estimated surface (LiDAR)")
    a1.scatter(uv[near, 0], uv[near, 1], s=4, c="orange", label="LiDAR points near seeds")
    a1.scatter(seeds_uv[:, 0], seeds_uv[:, 1], s=40, c="red", edgecolors="w", label="oracle seeds")
    a1.legend(loc="lower right", fontsize=7); a1.axis("off")
    a1.set_title(f"P{pallet['id']}: height err {r['height_err_cm']:+.1f} cm, {100 * r['precision']:.0f}% of points on "
                 f"this deck, covers {100 * r['free_deck_coverage']:.0f}% of free deck", fontsize=9)
    c = np.array(pallet["center"])
    sel = np.linalg.norm(P[:, :2] - c, axis=1) < 2.0
    a2.scatter(P[sel, 0], P[sel, 1], s=0.5, c="lightgray")
    a2.scatter(P[surf, 0], P[surf, 1], s=2, c="green")
    R = rot2(pallet["yaw"]); L, W = pallet["pallet_length"], pallet["pallet_width"]; w, d, _ = pallet["box_size"]
    def outline(cx, cy, a, b, **kw):
        q = np.array([[-a, -b], [a, -b], [a, b], [-a, b], [-a, -b]]) / 2 + [cx, cy]
        q = c + q @ R.T
        a2.plot(q[:, 0], q[:, 1], **kw)
    outline(0, 0, L, W, c="k", lw=1.5)
    for s in pallet["slots"]:
        outline(*s["center"], w, d, c="saddlebrown" if s["filled"] else "gray", lw=1 if s["filled"] else 0.5,
                ls="-" if s["filled"] else ":")
    # boundary: evidence points beyond each side, and each side drawn in its status colour
    for s in sides.values():
        a2.scatter(P[s["lower_idx"], 0], P[s["lower_idx"], 1], s=3, c="tab:blue")
        a2.scatter(P[s["upper_idx"], 0], P[s["upper_idx"], 1], s=3, c="tab:red")
    style = {"edge located": dict(c="tab:blue", lw=2.5), "edge bracketed": dict(c="tab:blue", lw=2.5, ls="--"),
             "blocked": dict(c="tab:orange", lw=2.5), "unknown": dict(c="m", lw=2.5, ls=":")}
    corner = lambda a_, b_: np.array([a_, b_]) @ rot2(theta).T
    ends = {"+a": ((box[0, 1], box[1, 0]), (box[0, 1], box[1, 1])), "-a": ((box[0, 0], box[1, 0]), (box[0, 0], box[1, 1])),
            "+b": ((box[0, 0], box[1, 1]), (box[0, 1], box[1, 1])), "-b": ((box[0, 0], box[1, 0]), (box[0, 1], box[1, 0]))}
    for name, (p, q) in ends.items():
        seg = np.array([corner(*p), corner(*q)])
        a2.plot(seg[:, 0], seg[:, 1], **style[sides[name]["status"]])
        mid = seg.mean(0); out = mid - c
        a2.text(*(mid + 0.12 * out / np.linalg.norm(out)), sides[name]["status"], fontsize=7, ha="center")
    a2.set_aspect("equal"); a2.set_xlim(c[0] - 1.5, c[0] + 1.5); a2.set_ylim(c[1] - 1.5, c[1] + 1.5)
    a2.set_title(f"green = surface, black = true pallet; sides: blue = edge (dashed: bracketed), orange = blocked, "
                 f"magenta = unknown\nevidence beyond sides: blue = lower than deck, red = above deck | "
                 f"angle err {r['angle_err_deg']:+.1f} deg, {100 * r['rect_precision']:.0f}% of rect is pallet, "
                 f"covers {100 * r['rect_recall']:.0f}% of pallet", fontsize=8)
    fig.tight_layout(); fig.savefig(f"{out_dir}/surface_ransac_p{pallet['id']}.png", dpi=80); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("scenes", nargs="+"); ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--run", help="output folder (default: a new results/<date_time>_surface_ransac/)")
    a = ap.parse_args()
    run_folder = new_run("surface_ransac", [__file__], a.run)
    allr = [r for s in a.scenes for r in run(s, not a.no_plot, run_folder)]
    print(f"\n{len(allr)} pallets")
    for diff in ("good", "partial", "hard"):
        rs = [r for r in allr if r["difficulty"] == diff]
        if rs:
            print(f"  {diff:8s} n={len(rs):2d}  |height err| median {np.median([abs(r['height_err_cm']) for r in rs]):.1f} cm"
                  f"  precision median {100 * np.median([r['precision'] for r in rs]):.0f}%"
                  f"  free-deck coverage median {100 * np.median([r['free_deck_coverage'] for r in rs]):.0f}%"
                  f"  |angle err| median {np.median([abs(r['angle_err_deg']) for r in rs]):.1f} deg"
                  f"  rect precision median {100 * np.median([r['rect_precision'] for r in rs]):.0f}%"
                  f"  rect recall median {100 * np.median([r['rect_recall'] for r in rs]):.0f}%")
    sides = [s for r in allr for s in r["sides"].values()]
    print(f"\n{len(sides)} sides:")
    for status in ("edge located", "edge bracketed", "blocked", "unknown"):
        ss = [s for s in sides if s["status"] == status]
        if not ss:
            continue
        line = f"  {status:15s} {len(ss):3d}  position err (estimate - truth, outward) median {np.median([s['err_cm'] for s in ss]):+.1f} cm"
        if status.startswith("edge"):
            line += (f", gap median {100 * np.median([s['gap'] for s in ss]):.0f} cm, "
                     f"true edge inside the gap for {sum(s['truth_in_gap'] for s in ss)}/{len(ss)}")
        print(line)
    json.dump(allr, open(run_folder / "surface_ransac_results.json", "w"), indent=1)
