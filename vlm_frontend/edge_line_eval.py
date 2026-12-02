"""Experiment: pixel-only box edges from a straight line fitted to each mask's boundary, projected onto the front plane.

For each boundary mask, the edge facing the opening is found in the image:
    upper beam    lowest mask pixel of every image column (the beam's lower boundary)
    lower beam    highest mask pixel of every column (its upper boundary)
    left upright  right-most mask pixel of every image row (its inner boundary)
    right upright left-most mask pixel of every row
only over the span of the opening (columns / rows whose boundary point, cast onto the front plane, lies between the
uprights less BEAM_END_MARGIN_M, or between the beams less 5 cm). A RANSAC line is fitted to those boundary points in the
image (1.5 px inlier tolerance, then a least-squares refit on the inliers), so stray mask pieces (the rear beam seen under
the decking, end connectors, signs) are outliers. The fitted line is cast onto a plane and the edge is the median bay
coordinate (z for beams, x for uprights) along it:
    line_plane    the front plane (the beam face), for all four edges
    line_post     uprights cast onto the post's own front face instead: the front plane moved to the median depth of
                  the upright's LiDAR points in front of it (LiDAR used for that depth only)
    rgb_edge      edge detection on the RGB image inside the mask instead of the mask's outline: per column (beams) /
                  row (uprights), the strongest brightness step (gray, Gaussian sigma EDGE_SIGMA_PX, sub-pixel peak)
                  within the EDGE_SEARCH share of the mask on the opening side (+2 px past it); the same RANSAC line,
                  cast onto the front plane (beams) or the post face (uprights). The mask's outline is the back edge
                  of a surface the camera sees (beam underside, upright side face); the brightness step between that
                  surface and the lit front face is the corner on the plane.
    lsd_edge      OpenCV's LSD line segment detector (refined, scale 1) on the gray image instead of the 1D step search:
                  segments on the mask (3 px tolerance), >= LSD_MIN_LEN_PX long, within LSD_MAX_TILT_DEG of the part's
                  direction; each scored by its contrast (gray LSD_SIDE_PX either side), with the same opening-side
                  window and darker-toward-the-opening rule; per column / row the highest-contrast segment; the same
                  RANSAC line and plane.
The front plane, the bay frame and the floor height come from the backend as it stands (clearance_check); its edges are
reported as "backend" for comparison. The floor edge has no pixel variant (the floor is not on the front plane).

usage (from the project root):
    python vlm_frontend/edge_line_eval.py isaac_sim_scenes/firecode_rack_scenes_hard_25 isaac_sim_scenes/firecode_rack_scenes_hard \
        --masks vlm --answers results/2026-11-29_214522_vlm_reliability [--figs 3]
writes results/<date_time>_edge_line_<masks>/ (command.txt, rows.json, summary.md, figs/)
"""
import argparse, json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2
import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main as fe                                                                    # noqa: E402
import clearance_check as cc                                                         # noqa: E402
from grid_viz import bay_queries                                                     # noqa: E402
from mask_points_viz import front_face_x                                             # noqa: E402
from run_dir import new_run                                                          # noqa: E402

IN = 0.0254
LINE_TOL_PX = 1.5
EDGE_SIGMA_PX = 1.0         # Gaussian smoothing of the gray image before the gradient
EDGE_SEARCH = 0.6           # share of the mask's extent (per column / row), on the opening side, searched for the edge
VIEW_MARGIN_M = 0.05        # m: the camera sees a beam's underside / top or an upright's inner face if it is this far past it
LSD_MIN_LEN_PX = 6.0        # shorter LSD segments are ignored
LSD_MAX_TILT_DEG = 60.0     # segments more than this off the part's direction (horizontal beams, vertical uprights) are ignored
LSD_SIDE_PX = 2.0           # contrast of a segment: gray this far either side of it
LSD_MIN_CONTRAST = 15.0     # gray levels: weaker segments are not edges
EDGE_MIN_STEP = 8.0         # gray levels per pixel: weaker steps are not edges
UPRIGHT_SPAN_MARGIN_M = 0.05
SIDES = {"upper_beam": "bottom", "lower_beam": "top", "left_upright": "right", "right_upright": "left"}
FIELD = {"upper_beam": "upper_bound", "lower_beam": "lower_bound", "left_upright": "left_upright",
         "right_upright": "right_upright"}


def boundary(mask: np.ndarray, side: str) -> np.ndarray:
    """(N, 2) continuous image points (u, v) on the mask's boundary on `side`, one per column (top / bottom) or row."""
    m = np.asarray(mask, bool)
    if m.ndim == 3:
        m = m.any(0)
    H, W = m.shape
    if side in ("top", "bottom"):
        cols = np.where(m.any(0))[0]
        sub = m[:, cols]
        v = np.argmax(sub, 0) if side == "top" else H - np.argmax(sub[::-1], 0)    # pixel border: top of first / bottom of last
        return np.stack([cols + 0.5, v.astype(float)], 1)
    rows = np.where(m.any(1))[0]
    sub = m[rows]
    u = np.argmax(sub, 1) if side == "left" else W - np.argmax(sub[:, ::-1], 1)
    return np.stack([u.astype(float), rows + 0.5], 1)


def rgb_edge_points(gray: np.ndarray, mask: np.ndarray, side: str, darker_toward_opening: bool = False) -> np.ndarray:
    """(N, 2) continuous image points (u, v): per column (top / bottom) or row (left / right) of the mask, the
    strongest brightness step within the EDGE_SEARCH share of the mask on `side` (+2 px past it), sub-pixel.
    darker_toward_opening: only steps where the image gets darker toward the opening count (the lit front face meeting
    a shaded underside / side face the camera sees); otherwise steps of either sign."""
    m = np.asarray(mask, bool)
    if m.ndim == 3:
        m = m.any(0)
    vertical = side in ("top", "bottom")
    I = gray if vertical else gray.T                      # scan along axis 0
    M = m if vertical else m.T
    far_side = side in ("bottom", "right")                # the opening is past the mask's high end
    d = np.diff(I, axis=0)                                # d[i] = I[i + 1] - I[i]: the step at boundary i + 1
    if darker_toward_opening:
        g = np.clip(-d if far_side else d, 0, None)
    else:
        g = np.abs(d)
    out = []
    for k in np.where(M.any(0))[0]:
        idx = np.where(M[:, k])[0]
        lo, hi = idx.min(), idx.max() + 1                 # mask spans boundaries lo .. hi
        ext = hi - lo
        a, b = (hi - EDGE_SEARCH * ext, hi + 2) if far_side else (lo - 2, lo + EDGE_SEARCH * ext)
        bs = np.arange(max(int(np.ceil(a)), 1), min(int(np.floor(b)), len(I) - 1) + 1)
        if len(bs) < 3:
            continue
        mag = g[bs - 1, k]
        j = int(np.argmax(mag))
        if mag[j] < EDGE_MIN_STEP:
            continue
        pos = float(bs[j])
        if 0 < j < len(bs) - 1:                           # parabola through the peak and its neighbours
            l, c, r = mag[j - 1], mag[j], mag[j + 1]
            den = l - 2 * c + r
            if den < 0:
                pos += 0.5 * (l - r) / den
        out.append((k + 0.5, pos))
    p = np.array(out).reshape(-1, 2)
    return p if vertical else p[:, ::-1]


def lsd_segments(gray: np.ndarray) -> np.ndarray:
    """(N, 4) LSD segments (u1, v1, u2, v2) in this file's pixel convention (pixel i covers [i, i + 1))."""
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD, 1.0)
    L = lsd.detect(np.clip(gray, 0, 255).astype(np.uint8))[0]
    return np.zeros((0, 4)) if L is None else L.reshape(-1, 4).astype(float) + 0.5    # OpenCV: pixel centres at integers


def lsd_edge_points(gray: np.ndarray, segs: np.ndarray, mask: np.ndarray, side: str,
                    darker_toward_opening: bool = False) -> np.ndarray:
    """(N, 2) image points (u, v): per column (top / bottom) or row (left / right) of the mask, the point of the
    highest-contrast LSD segment within the EDGE_SEARCH share of the mask on `side` (+2 px past it)."""
    m = np.asarray(mask, bool)
    if m.ndim == 3:
        m = m.any(0)
    H, W = m.shape
    vertical = side in ("top", "bottom")                  # beams: near-horizontal segments, one point per column
    d = segs[:, 2:] - segs[:, :2]
    length = np.hypot(d[:, 0], d[:, 1])
    tilt = np.degrees(np.arctan2(np.abs(d[:, 1]), np.abs(d[:, 0])))          # 0 = horizontal
    ok = (length >= LSD_MIN_LEN_PX) & ((tilt < LSD_MAX_TILT_DEG) if vertical else (tilt > 90 - LSD_MAX_TILT_DEG))
    dil = ndimage.binary_dilation(m, iterations=3)
    mid = (segs[:, :2] + segs[:, 2:]) / 2
    mi = np.clip(np.floor(mid).astype(int), 0, [W - 1, H - 1])
    ok &= dil[mi[:, 1], mi[:, 0]]
    opening = np.array({"bottom": (0, 1), "top": (0, -1), "right": (1, 0), "left": (-1, 0)}[side], float)
    far_side = side in ("bottom", "right")
    M = m if vertical else m.T
    best = {}                                             # scan line k -> (contrast, position along the scan)
    for s, ln in zip(segs[ok], length[ok]):
        t = (s[2:] - s[:2]) / ln
        nrm = np.array([-t[1], t[0]])
        if nrm @ opening < 0:
            nrm = -nrm                                    # normal pointing toward the opening
        q = s[:2] + np.linspace(0, 1, max(int(ln), 2))[:, None] * (s[2:] - s[:2])
        side_val = lambda pts: ndimage.map_coordinates(gray, [pts[:, 1] - 0.5, pts[:, 0] - 0.5], order=1, mode="nearest")  # noqa: E731
        c = float(np.median(side_val(q + LSD_SIDE_PX * nrm) - side_val(q - LSD_SIDE_PX * nrm)))   # opening side - far side
        if darker_toward_opening and c >= 0:
            continue
        if abs(c) < LSD_MIN_CONTRAST:
            continue
        a_, b_ = (0, 1) if vertical else (1, 0)           # scan-line coordinate, position coordinate
        ks = np.arange(int(np.ceil(min(s[a_], s[a_ + 2]) - 0.5)), int(np.floor(max(s[a_], s[a_ + 2]) - 0.5)) + 1)
        for k in ks:
            if not (0 <= k < M.shape[1]) or not M[:, k].any():
                continue
            x = k + 0.5
            pos = s[b_] + (s[b_ + 2] - s[b_]) * (x - s[a_]) / (s[a_ + 2] - s[a_]) if s[a_ + 2] != s[a_] else s[b_]
            idx = np.where(M[:, k])[0]
            lo, hi = idx.min(), idx.max() + 1
            ext = hi - lo
            a, b = (hi - EDGE_SEARCH * ext, hi + 2) if far_side else (lo - 2, lo + EDGE_SEARCH * ext)
            if a <= pos <= b and abs(c) > best.get(k, (0, 0))[0]:
                best[k] = (abs(c), pos)
    p = np.array([(k + 0.5, pos) for k, (_, pos) in sorted(best.items())]).reshape(-1, 2)
    return p if vertical else p[:, ::-1]


def ransac_line(p: np.ndarray, along: int, iters: int = 300, seed: int = 0):
    """Line c = a * t + b with t = p[:, along], c = the other coordinate; returns (a, b, inlier mask)."""
    t, c = p[:, along], p[:, 1 - along]
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iters):
        i, j = rng.choice(len(p), 2, replace=False)
        if abs(t[j] - t[i]) < 2:
            continue
        a = (c[j] - c[i]) / (t[j] - t[i])
        inl = np.abs(c - (a * t + c[i] - a * t[i])) / np.hypot(1, a) < LINE_TOL_PX
        if best is None or inl.sum() > best.sum():
            best = inl
    a, b = np.polyfit(t[best], c[best], 1)
    return a, b, best


def cast(uv: np.ndarray, K, T, n, off) -> np.ndarray:
    """Continuous image points -> intersections of their camera rays with the plane n.x + off = 0 (map frame)."""
    rays = np.stack([(uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(uv))], -1) @ T[:3, :3].T
    c = T[:3, 3]
    t = -(n @ c + off) / (rays @ n)
    return c + t[:, None] * rays


def line_edge(f: str, p, cube, K, T, n, off, span):
    """Fit a line to the edge points p (from boundary or rgb_edge_points) of mask `f` and cast it onto the plane
    (n, off). Returns (edge value, fit info)."""
    b = cube.to_bay(cast(p, K, T, n, off))
    beam = "beam" in f
    k = 0 if beam else 2                                      # beams: keep columns over the opening's x span
    keep = (b[:, k] > span[0]) & (b[:, k] < span[1])
    p = p[keep]
    if len(p) < 10:
        raise ValueError(f"{f}: only {len(p)} boundary points over the opening")
    along = 0 if beam else 1                                  # beams: v(u); uprights: u(v)
    a, bb, inl = ransac_line(p, along)
    t = p[:, along]
    q = np.stack([t, a * t + bb], 1) if beam else np.stack([a * t + bb, t], 1)
    e = cube.to_bay(cast(q, K, T, n, off))
    val = float(np.median(e[:, 2] if beam else e[:, 0]))
    return val, dict(points=p, inliers=inl, line=q, spread=float(np.ptp(e[:, 2] if beam else e[:, 0])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--masks", choices=["truth", "vlm"], default="truth")
    ap.add_argument("--answers", type=Path)
    ap.add_argument("--figs", type=int, default=0, help="draw this many bays per dataset")
    a = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    run = new_run(f"edge_line_{a.masks}", [__file__, root / "lidar_backend/clearance_check.py"])
    (run / "figs").mkdir(exist_ok=True)
    rows = []
    for d in map(Path, a.datasets):
        jobs, n_fig = {}, 0
        for line in (d / "questions.jsonl").read_text().splitlines():
            q = json.loads(line)
            jobs.setdefault(q["scene"], {})[q["bay_number"]] = (q["bay_number"], q["bay_index"], q["level"])
        for sname, js in sorted(jobs.items()):
            scene = d / sname
            sc = json.loads((scene / "scene.json").read_text())
            rgb, K, T = fe.load_scene(scene)
            gray_raw = rgb.astype(float) @ [0.299, 0.587, 0.114]
            gray = ndimage.gaussian_filter(gray_raw, EDGE_SIGMA_PX)
            segs = lsd_segments(gray_raw)
            scans = fe.load_scans(scene, sweep=False)[0]
            pts = np.concatenate([s.points for s in scans])
            origins = np.array([s.origin for s in scans])
            for bay, bi, lv, query in bay_queries(scene, rgb, list(js.values()), a.masks, a.answers):
                row = dict(dataset=d.name, scene=sname, bay=bay, level=lv)
                rows.append(row)
                if isinstance(query, str):
                    row["error"] = query
                    continue
                try:
                    n, off, *_ = cc.estimate_front_plane(pts, K, T, query)
                    cube = cc.bay_cube(pts, K, T, query, n, off, origins)
                except ValueError as e:
                    row["error"] = str(e)
                    continue
                lvl = sc["bays"][bi]["levels"][lv]
                fx = front_face_x(sc, bi)
                zm = (cube.lo[2] + cube.hi[2]) / 2
                tx = sorted(cube.to_bay(np.array([[fx, y, zm] for y in sc["bays"][bi]["clear_y_range"]]))[:, 0])
                truth = {"left_upright": tx[0], "right_upright": tx[1], "lower_beam": lvl["support_z"],
                         "upper_beam": lvl["beam_above_bottom_z"]}
                backend = {"left_upright": cube.lo[0], "right_upright": cube.hi[0],
                           "lower_beam": cube.lo[2] - cc.SUPPORT_CLEARANCE, "upper_beam": cube.hi[2] + cc.TOP_CLEARANCE}
                cam_x = cube.to_bay(T[:3, 3][None])[0, 0]
                uv, _, vis = cc.camera_view(pts, K, T, cc.mask_shape(query))
                res, fits = {}, {}
                for f in SIDES:
                    m = getattr(query, FIELD[f])
                    r = dict(truth=truth[f], backend=backend[f], source=cube.edge_source.get(
                        {"upper_beam": "upper", "lower_beam": "lower", "left_upright": "left", "right_upright": "right"}[f]))
                    if "upright" in f:
                        r["inner_face_visible"] = bool(cam_x > truth[f] if f == "left_upright" else cam_x < truth[f])
                    if m is None or m.is_floor:
                        res[f] = r
                        continue
                    beam = "beam" in f
                    span = ((cube.lo[0] + cc.BEAM_END_MARGIN_M, cube.hi[0] - cc.BEAM_END_MARGIN_M) if beam else
                            (backend["lower_beam"] + UPRIGHT_SPAN_MARGIN_M, backend["upper_beam"] - UPRIGHT_SPAN_MARGIN_M))
                    try:
                        pb = boundary(m.masks_2d, SIDES[f])
                        pa = rgb_edge_points(gray, m.masks_2d, SIDES[f])
                        r["line_plane"], fits[f] = line_edge(f, pb, cube, K, T, n, off, span)
                        # does the camera see the surface that forms this edge? (from the mask-outline edge: pixels only)
                        cam = cube.to_bay(T[:3, 3][None])[0]
                        e0 = r["line_plane"]
                        r["cam_sees_surface"] = bool({"upper_beam": cam[2] < e0 - VIEW_MARGIN_M,
                                                      "lower_beam": cam[2] > e0 + VIEW_MARGIN_M,
                                                      "left_upright": cam[0] > e0 + VIEW_MARGIN_M,
                                                      "right_upright": cam[0] < e0 - VIEW_MARGIN_M}[f])
                        pe = rgb_edge_points(gray, m.masks_2d, SIDES[f], darker_toward_opening=r["cam_sees_surface"])
                        pl = lsd_edge_points(gray_raw, segs, m.masks_2d, SIDES[f], darker_toward_opening=r["cam_sees_surface"])
                        r["spread_m"] = fits[f]["spread"]
                        r["inlier_share"] = float(fits[f]["inliers"].mean())
                        if not beam:                          # cast onto the post's own front face
                            bb = cube.to_bay(pts[cc.points_in_mask(m, uv, vis)])
                            front = bb[(bb[:, 1] < -0.01) & (bb[:, 1] > -cc.UPRIGHT_PLANE_TOL), 1]
                            if len(front):
                                y_post = float(np.median(front))
                                r["post_depth_m"] = y_post
                                r["line_post"], _ = line_edge(f, pb, cube, K, T, n, off + y_post, span)
                                r["rgb_edge"], fits[f + "_rgb"] = line_edge(f, pe, cube, K, T, n, off + y_post, span)
                                r["rgb_any_sign"], _ = line_edge(f, pa, cube, K, T, n, off + y_post, span)
                                try:
                                    r["lsd_edge"], fits[f + "_lsd"] = line_edge(f, pl, cube, K, T, n, off + y_post, span)
                                except ValueError as e:
                                    r["lsd_error"] = str(e)
                        else:
                            r["rgb_edge"], fits[f + "_rgb"] = line_edge(f, pe, cube, K, T, n, off, span)
                            r["rgb_any_sign"], _ = line_edge(f, pa, cube, K, T, n, off, span)
                            try:
                                r["lsd_edge"], fits[f + "_lsd"] = line_edge(f, pl, cube, K, T, n, off, span)
                            except ValueError as e:
                                r["lsd_error"] = str(e)
                    except ValueError as e:
                        r["line_error"] = str(e)
                    res[f] = r
                row["edges"] = res
                if n_fig < a.figs:
                    n_fig += 1
                    draw(run / "figs" / f"{d.name}_{sname}_bay{bay}.png", rgb, query, fits,
                         f"{d.name}/{sname} bay {bay} (level {lv}), masks: {a.masks}")
                print(f"{d.name}/{sname} bay {bay}: " + ", ".join(
                    f"{f}: backend {(r['backend'] - r['truth']) / IN:+.2f} rgb {(r.get('rgb_edge', np.nan) - r['truth']) / IN:+.2f}"
                    for f, r in res.items()), flush=True)
    (run / "rows.json").write_text(json.dumps(rows, indent=1))
    (run / "summary.md").write_text(summarize(rows, a.masks, a.answers))
    print((run / "summary.md").read_text())
    print("->", run)


def err(f, r, key):
    """Signed error in inches, + = the box is smaller than the opening (safe) on that side."""
    d = (r[key] - r["truth"]) / IN
    return {"upper_beam": -d, "lower_beam": d, "left_upright": d, "right_upright": -d}[f]


def summarize(rows, masks, answers) -> str:
    ok4 = lambda r: True                                                           # noqa: E731
    if masks == "vlm" and answers:
        rel = {(x["dataset"], x["scene"], x["bay"]): x for x in json.loads((answers / "summary.json").read_text())["rows"]}
        ok4 = lambda r: all(v["outcome"] == "correct" for v in rel[(r["dataset"], r["scene"], r["bay"])]["scores"].values())  # noqa: E731
    md = [f"# Pixel line-fit edges vs the backend (masks: {masks})\n",
          "Error in inches, signed so that + = the box is smaller than the opening on that side (safe), - = larger "
          "(unsafe). mean [min, max] over the bays." + (" Only bays where GPT picked all four parts correctly." if masks == "vlm" else ""),
          "", "| edge | group | n | backend | mask outline, front plane | mask outline, post face | RGB edge, strongest step "
          "| RGB edge, darker toward the opening where the camera sees the surface | LSD (same rules) |",
          "|---|---|---|---|---|---|---|---|---|"]
    use = [r for r in rows if "edges" in r and ok4(r)]
    groups = {"upper_beam": [("floor bays", lambda r, e: r["level"] == 0), ("raised bays", lambda r, e: r["level"] > 0)],
              "lower_beam": [("raised bays", lambda r, e: r["level"] > 0)],
              "left_upright": [("inner face visible", lambda r, e: e["inner_face_visible"]),
                               ("inner face hidden", lambda r, e: not e["inner_face_visible"])],
              "right_upright": [("inner face visible", lambda r, e: e["inner_face_visible"]),
                                ("inner face hidden", lambda r, e: not e["inner_face_visible"])]}
    for f, gs in groups.items():
        for g, sel in gs:
            es = [(r, r["edges"][f]) for r in use if f in r["edges"] and sel(r, r["edges"][f]) and "line_plane" in r["edges"][f]]
            if not es:
                continue
            cells = []
            for key in ("backend", "line_plane", "line_post", "rgb_any_sign", "rgb_edge", "lsd_edge"):
                v = np.array([err(f, e, key) for _, e in es if key in e])
                cells.append(f"{v.mean():+.2f} [{v.min():+.2f}, {v.max():+.2f}]" if len(v) else "-")
            md.append(f"| {f} | {g} | {len(es)} | " + " | ".join(cells) + " |")
    fails = [r for r in use if "edges" in r and any("line_error" in e for e in r["edges"].values())]
    lfails = sum("lsd_error" in e for r in use for e in r["edges"].values())
    md.append(f"\nLine fit failed on {len(fails)} bays; the LSD line on {lfails} edges.")
    return "\n".join(md) + "\n"


def draw(path, rgb, query, fits, title):
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(rgb)
    for f, fit in fits.items():
        p, inl, q = fit["points"], fit["inliers"], fit["line"]
        col = "#ff6d00" if f.endswith("_lsd") else "#76ff03" if f.endswith("_rgb") else "#00e5ff"
        ax.plot(*p[~inl].T, "x", ms=3, c="#d81b60")
        ax.plot(*p[inl].T, ".", ms=2, c=col)
        ax.plot(*q[[0, -1]].T, "-", c="#ffd600" if col == "#00e5ff" else col, lw=1.0)
    allp = np.vstack([fit["points"] for fit in fits.values()]) if fits else np.array([[0, 0], rgb.shape[1::-1]])
    lo, hi = allp.min(0) - 40, allp.max(0) + 40
    ax.set_xlim(max(lo[0], 0), min(hi[0], rgb.shape[1])); ax.set_ylim(min(hi[1], rgb.shape[0]), max(lo[1], 0))
    ax.set_title(title + "\nmask outline: points (cyan), line (yellow); RGB step edge (green); LSD edge (orange); "
                         "outliers (magenta x)", fontsize=10)
    ax.axis("off")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
