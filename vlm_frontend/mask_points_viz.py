"""Show which LiDAR points land on the bay's boundary masks, which of them the backend keeps, and what they really hit.

For each requested bay this runs the same mask -> point association as clearance_check (camera_view z-buffer,
points_in_mask, the front-post band for the uprights, beam pixels cast onto the front plane) on the reference scan,
and draws one figure:
    (a) the image around the bay: the four picked masks, and every LiDAR point whose projection lands on one of them
          filled circle  visible to the camera and really on the picked part (lidar_labels.npy)
          black cross    visible, but really on something else (another rack part, a load, the building)
          grey dot       on the mask but hidden behind nearer points (rejected by the z-buffer test)
    (b) side view (world x = distance from the rack face, world z): visible points on the beam masks and uprights,
        the estimated front plane, the front-post band, and the estimated vs true bottom / top of the opening
    (c) top view (world y along the beam, world x): visible points on the upright masks, the front-post band, and the
        estimated vs true left / right edges
    (d) heights of the beam-mask pixels cast onto the front plane (what sets the bottom / top edges), same z axis as (b)

Masks: --masks vlm (default) re-runs SAM 3 on the image and uses the GPT picks saved by a reliability_sweep run;
--masks truth uses the true front-face masks (prompt_sweep.scene_truth).

usage (from the project root, dl env):
    python vlm_frontend/mask_points_viz.py isaac_sim_scenes/firecode_rack_scenes_hard/scene_001:37,89,97 \
        isaac_sim_scenes/firecode_rack_scenes_hard_25/scene_002:78,57,34 --answers results/2026-11-28_150623_vlm_reliability
writes results/<date_time>_mask_points_<masks>/ (command.txt, summary.md, <dataset>/<scene>/bay<NN>.png)
"""
import argparse, json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import main as fe                                                                    # noqa: E402
import clearance_check as cc                                                         # noqa: E402
from grid_viz import CROP_MARGIN_PX, IN, bay_queries, to_world                       # noqa: E402
from reliability_sweep import true_bounds                                            # noqa: E402
from run_dir import new_run, scene_out                                               # noqa: E402

FIELDS = {"left_upright": "left_upright", "right_upright": "right_upright",       # report field -> query attribute
          "upper_beam": "upper_bound", "lower_beam": "lower_bound"}
COLOUR = {"left_upright": "#e41a1c", "right_upright": "#377eb8", "upper_beam": "#ffbf00", "lower_beam": "#4daf4a"}
RACK = ("rack_beam", "rack_upright")


def point_truth(scene: Path, sc: dict):
    """Per reference-scan point: the name of the object it hit and that object's category ('building' for env/)."""
    labels = np.load(scene / "lidar_labels.npy")
    names = np.array(sc["label_names"] + ["?"])
    cat_of = {o["name"]: o["category"] for o in sc["objects"]}
    lab = np.where((labels >= 0) & (labels < len(names) - 1), labels, len(names) - 1)
    hit = names[lab]
    cat = np.array([cat_of.get(n, "building" if n.startswith("env/") else "other") for n in hit])
    return hit, cat


def on_part(hit: np.ndarray, part: str | None) -> np.ndarray:
    """True where the point hit the true part (a frame 'upright_2' is made of 'upright_2_0', 'upright_2_3', ...)."""
    if part is None:
        return np.zeros(len(hit), bool)
    if part == "floor":
        return (hit == "env/SM_floor") | np.char.startswith(hit.astype(str), "env/SM_FloorDecal")
    return (hit == part) | np.char.startswith(hit.astype(str), part + "_")


def mask_of(query, field):
    m = getattr(query, FIELDS[field])
    if m is None:
        return None
    m = np.asarray(m.masks_2d, bool)
    return m.any(0) if m.ndim == 3 else m


def front_face_x(sc: dict, bi: int) -> float:
    """World x of the true front face of bay bi (the rack faces +x): front of its uprights."""
    return max(o["aabb_max"][0] for o in sc["objects"]
               if o["category"] == "rack_upright" and o["name"].split("_")[1] in (str(bi), str(bi + 1)))


def analyse(scene: Path, sc: dict, rgb, K, T, pts, origin, hit, cat, bay, bi, lv, query, scores):
    shape = rgb.shape[:2]
    uv, _, visible = cc.camera_view(pts, K, T, shape)
    H, W = shape
    u, v = np.floor(uv[:, 0]).astype(int), np.floor(uv[:, 1]).astype(int)
    inside = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    truth_parts = true_bounds(scene, bi, lv)
    level = sc["bays"][bi]["levels"][lv]

    per = {}
    for f in FIELDS:
        m = mask_of(query, f)
        if m is None:
            continue
        on = np.zeros(len(pts), bool)
        on[inside] = m[v[inside], u[inside]]
        per[f] = dict(mask=m, on=on, vis=on & visible, hid=on & ~visible,
                      right=on & visible & on_part(hit, truth_parts[f]), pick=getattr(query, FIELDS[f]).mask_ids)

    cube, err = None, None
    try:
        views = [cc.View(cc.LidarScan(pts, origin), K, T, query)]
        n, off, *_ = plane = cc.estimate_front_plane(views)
        cube = cc.bay_cube(views, plane)
    except ValueError as e:
        err = str(e)

    rows = []
    for f, d in per.items():
        r = {"field": f, "pick": d["pick"], "outcome": scores.get(f, {}).get("outcome", "-") if scores else "-",
             "true_part": truth_parts[f], "mask_px": int(d["mask"].sum()), "on_mask": int(d["on"].sum()),
             "visible": int(d["vis"].sum()), "hidden": int(d["hid"].sum()), "right_part": int(d["right"].sum())}
        wrong_cats = cat[d["vis"] & ~d["right"]]
        r["wrong_by_cat"] = {c: int((wrong_cats == c).sum()) for c in np.unique(wrong_cats)}
        if cube is not None and "upright" in f:
            yb = cube.to_bay(pts[d["vis"]])[:, 1]
            r["front_post"] = int((np.abs(yb) < cc.UPRIGHT_PLANE_TOL).sum())
        rows.append(r)

    edges = None
    if cube is not None:
        zm, xm = (cube.lo[2] + cube.hi[2]) / 2, (cube.lo[0] + cube.hi[0]) / 2
        ys = sorted(to_world(cube, x, 0.0, zm)[1] for x in (cube.lo[0], cube.hi[0]))
        edges = dict(y=ys, z_lo=to_world(cube, xm, 0.0, cube.lo[2] - cc.SUPPORT_CLEARANCE)[2],
                     z_hi=to_world(cube, xm, 0.0, cube.hi[2] + cc.TOP_CLEARANCE)[2], x_plane=to_world(cube, xm, 0.0, zm)[0],
                     true_y=sc["bays"][bi]["clear_y_range"], true_z=(level["support_z"], level["beam_above_bottom_z"]))
        zs = np.linspace(-0.2, 7.8, 50)
        edges["plane_xz"] = to_world(cube, xm, 0.0, zs)[:, [0, 2]]
        edges["plane_xy"] = to_world(cube, np.linspace(cube.lo[0] - 1, cube.hi[0] + 1, 50), 0.0, zm)[:, [1, 0]]
        edges["tilt_deg"] = float(np.degrees(np.arcsin(np.clip(abs(n[2]), 0, 1))))
        edges["plane_off_cm"] = {k: (to_world(cube, xm, 0.0, z)[0] - front_face_x(sc, bi)) * 100
                                 for k, z in (("bottom", cube.lo[2]), ("top", cube.hi[2]))}
        edges["err_in"] = dict(left=(ys[0] - edges["true_y"][0]) / IN, right=(ys[1] - edges["true_y"][1]) / IN,
                               bottom=(edges["z_lo"] - edges["true_z"][0]) / IN,
                               top=(edges["z_hi"] - edges["true_z"][1]) / IN)
        # beam-mask pixels cast onto the front plane, between the uprights (what bay_cube takes the percentiles of)
        cast = {}
        edges["cast_bay_z"] = {}
        for f, d in per.items():
            b = cube.to_bay(cc.pixels_on_plane(d["mask"], K, T, n, off))
            if "beam" in f and getattr(query, FIELDS[f]).is_floor:
                continue                                     # the floor height comes from its LiDAR points
            if "beam" in f:
                b = b[(b[:, 0] > cube.lo[0]) & (b[:, 0] < cube.hi[0])]
                edges["cast_bay_z"][f] = b[:, 2]
            elif query.lower_bound is not None and query.upper_bound is not None:
                continue                                     # upright pixels only matter for a missing beam
            cast[f] = to_world(cube, b[:, 0], b[:, 1], b[:, 2])[:, 2]
        edges["cast_z"] = cast
        # true and estimated edges in the bay frame (x along the beam, z up), for the per-mask histograms
        y_mid = float(np.mean(edges["true_y"]))
        zm_w = to_world(cube, xm, 0.0, zm)[2]
        tx = sorted(cube.to_bay(np.array([[edges["x_plane"], y, zm_w] for y in edges["true_y"]]))[:, 0])
        tz = [cube.to_bay(np.array([[edges["x_plane"], y_mid, z]]))[0, 2] for z in edges["true_z"]]
        edges["bay_edges"] = {"left_upright": (cube.lo[0], tx[0]), "right_upright": (cube.hi[0], tx[1]),
                              "lower_beam": (cube.lo[2] - cc.SUPPORT_CLEARANCE, tz[0]), "upper_beam": (cube.hi[2] + cc.TOP_CLEARANCE, tz[1])}
    return dict(per=per, uv=uv, cube=cube, error=err, rows=rows, edges=edges, x_face=front_face_x(sc, bi), level=level)


def draw(path: Path, rgb, pts, A, title):
    per, uv, E = A["per"], A["uv"], A["edges"]
    fig = plt.figure(figsize=(19, 10.5))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.6, 1.0, 0.45], height_ratios=[1, 1], wspace=0.22, hspace=0.25)
    ax_img = fig.add_subplot(gs[:, 0])
    ax_side = fig.add_subplot(gs[0, 1])
    ax_hist = fig.add_subplot(gs[0, 2], sharey=ax_side)
    ax_top = fig.add_subplot(gs[1, 1:])

    # (a) image crop around the masks
    union = np.zeros(rgb.shape[:2], bool)
    for d in per.values():
        union |= d["mask"]
    vv, uu = np.nonzero(union)
    H, W = union.shape
    u0, u1 = max(uu.min() - CROP_MARGIN_PX, 0), min(uu.max() + CROP_MARGIN_PX, W)
    v0, v1 = max(vv.min() - CROP_MARGIN_PX, 0), min(vv.max() + CROP_MARGIN_PX, H)
    img = rgb.astype(float) / 255 * 0.55
    for f, d in per.items():
        c = np.array(matplotlib.colors.to_rgb(COLOUR[f]))
        img[d["mask"]] = img[d["mask"]] * 0.45 + c * 0.55
    ax_img.imshow(img[v0:v1, u0:u1], extent=(u0, u1, v1, v0))
    for f, d in per.items():
        h = d["hid"]
        ax_img.scatter(uv[h, 0], uv[h, 1], s=4, c="#9e9e9e", lw=0)
        w = d["vis"] & ~d["right"]
        ax_img.scatter(uv[w, 0], uv[w, 1], s=22, c="k", marker="x", lw=0.9)
        r = d["right"]
        ax_img.scatter(uv[r, 0], uv[r, 1], s=14, c=COLOUR[f], edgecolors="k", lw=0.3)
    ax_img.set_xlim(u0, u1)
    ax_img.set_ylim(v1, v0)
    ax_img.set_title("(a) picked masks and the LiDAR points on them", fontsize=11)
    handles = [Line2D([], [], ls="", marker="o", mfc=COLOUR[f], mec="k", ms=7,
                      label=f"{f.replace('_', ' ')} ({d['pick']}): {d['right'].sum()} on the part, "
                            f"{(d['vis'] & ~d['right']).sum()} elsewhere, {d['hid'].sum()} hidden")
               for f, d in per.items()]
    handles += [Line2D([], [], ls="", marker="x", mec="k", ms=7, label="visible, really on something else"),
                Line2D([], [], ls="", marker="o", mfc="#9e9e9e", mec="none", ms=4, label="on the mask, hidden (z-buffer)")]
    ax_img.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.02), fontsize=9, ncol=1, frameon=False)

    # (b) side view and (c) top view, world frame (the rack faces +x)
    for f, d in per.items():
        P = pts[d["vis"]]
        right = d["right"][d["vis"]]
        for ax, (i, j) in ((ax_side, (0, 2)), (ax_top, (1, 0))):
            if ax is ax_top and "beam" in f:
                continue
            ax.scatter(P[right, i], P[right, j], s=10, c=COLOUR[f], edgecolors="k", lw=0.2)
            ax.scatter(P[~right, i], P[~right, j], s=18, c="k", marker="x", lw=0.8)
    ax_side.axvline(A["x_face"], c="k", lw=1, ls=":", label="upright front face (true)")
    ax_top.axhline(A["x_face"], c="k", lw=1, ls=":")
    if E is not None:
        for ax, axv in ((ax_side, True), (ax_top, False)):
            band = (E["x_plane"] - cc.UPRIGHT_PLANE_TOL, E["x_plane"] + cc.UPRIGHT_PLANE_TOL)
            (ax.axvspan if axv else ax.axhspan)(*band, color="#7e57c2", alpha=0.12,
                                                 label=f"front-post band (±{cc.UPRIGHT_PLANE_TOL * 100:.0f} cm)")
            tr = E["plane_xz"] if axv else E["plane_xy"]
            ax.plot(tr[:, 0], tr[:, 1], c="#7e57c2", lw=1.2, label="estimated front plane")
        for z, ls, lab in ((E["z_lo"], "-", "estimated bottom / top"), (E["z_hi"], "-", None),
                           (E["true_z"][0], "--", "true bottom / top"), (E["true_z"][1], "--", None)):
            ax_side.axhline(z, c="#d81b60" if ls == "-" else "k", ls=ls, lw=1.2, label=lab)
            ax_hist.axhline(z, c="#d81b60" if ls == "-" else "k", ls=ls, lw=1.2)
        for y, ls, lab in ((E["y"][0], "-", "estimated left / right"), (E["y"][1], "-", None),
                           (E["true_y"][0], "--", "true left / right"), (E["true_y"][1], "--", None)):
            ax_top.axvline(y, c="#d81b60" if ls == "-" else "k", ls=ls, lw=1.2, label=lab)
        for f, z in E["cast_z"].items():
            if len(z):
                ax_hist.hist(z, bins=120, orientation="horizontal", color=COLOUR[f], alpha=0.75 if "beam" in f else 0.4,
                             log=True, label=f"{f.replace('_', ' ')} pixels")
        e = E["err_in"]
        ax_side.set_title(f"(b) side view: bottom {e['bottom']:+.2f} in, top {e['top']:+.2f} in\nplane tilt "
                          f"{E['tilt_deg']:.1f} deg, {-E['plane_off_cm']['bottom']:.1f} / "
                          f"{-E['plane_off_cm']['top']:.1f} cm behind the upright face (bottom / top)", fontsize=10)
        ax_top.set_title(f"(c) top view, upright points: left {e['left']:+.2f} in, right {e['right']:+.2f} in",
                         fontsize=11)
        # zoom the top view on the two posts
        ax_top.set_xlim(min(E["y"][0], E["true_y"][0]) - 0.35, max(E["y"][1], E["true_y"][1]) + 0.35)
    else:
        ax_side.set_title(f"(b) no bay box: {A['error']}", fontsize=10)
        ax_top.set_title("(c) top view, upright points", fontsize=11)
    ax_side.set_xlim(A["x_face"] - 1.2, A["x_face"] + 0.6)
    ax_top.set_ylim(A["x_face"] - 1.2, A["x_face"] + 0.6)
    ax_side.set_xlabel("world x (m): rack interior  <-  -> aisle")
    ax_side.set_ylabel("world z (m)")
    ax_top.set_xlabel("world y (m), along the beam")
    ax_top.set_ylabel("world x (m)")
    ax_hist.set_title("(d) mask pixels\ncast on the plane", fontsize=10)
    ax_hist.set_xlabel("pixels (log)")
    plt.setp(ax_hist.get_yticklabels(), visible=False)
    ax_side.legend(fontsize=8, loc="best")
    ax_top.legend(fontsize=8, loc="best")
    ax_hist.legend(fontsize=7, loc="best")
    for ax in (ax_side, ax_top):
        ax.grid(alpha=0.3)
    fig.suptitle(title, fontsize=13)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


HIST_HALF_M = 0.30          # histogram range: estimated edge +- this
HIST_BIN_M = 0.005


def draw_hist(path: Path, pts, A, title):
    """Per mask: histogram of the LiDAR points on it, bay-frame x for the uprights and bay-frame z for the beams."""
    per, cube, E = A["per"], A["cube"], A["edges"]
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    order = [("left_upright", 0, 0), ("right_upright", 0, 1), ("upper_beam", 1, 0), ("lower_beam", 1, 1)]
    for f, i, j in order:
        ax = axes[i, j]
        if f not in per:
            ax.text(0.5, 0.5, f"no {f.replace('_', ' ')} mask (no such bound for this level)", ha="center",
                    va="center", transform=ax.transAxes)
            ax.set_axis_off()
            continue
        d = per[f]
        k = 0 if "upright" in f else 2
        b = cube.to_bay(pts)
        est, true = E["bay_edges"][f]
        lo, hi = est - HIST_HALF_M, est + HIST_HALF_M
        bins = np.arange(lo, hi + HIST_BIN_M, HIST_BIN_M)
        groups = [(d["hid"], "#bdbdbd", "hidden from the camera (z-buffer)"),
                  (d["vis"] & ~d["right"], "#222222", "visible, really on something else"),
                  (d["right"], COLOUR[f], "visible, on the picked part")]
        vals = [b[m, k] for m, _, _ in groups]
        out = sum(int(((v < lo) | (v > hi)).sum()) for v in vals)
        ax.hist(vals, bins=bins, stacked=True, color=[g[1] for g in groups], label=[g[2] for g in groups])
        if "upright" in f:
            post = d["vis"] & (np.abs(b[:, 1]) < cc.UPRIGHT_PLANE_TOL)
            ax.hist(b[post, 0], bins=bins, histtype="step", color="#7e57c2", lw=1.6,
                    label=f"in the front-post band (used: {post.sum()})")
            pct = "99th" if f == "left_upright" else "1st"
            how = f"{pct} percentile"
            axis = "bay x (m), along the beam"
        else:
            z = E["cast_bay_z"].get(f, np.array([]))
            if len(z):
                tw = ax.twinx()
                tw.hist(z, bins=bins, histtype="step", color="#00897b", lw=1.4)
                tw.set_ylabel("mask pixels cast on the plane", color="#00897b")
                tw.tick_params(axis="y", colors="#00897b")
            src = A["cube"].edge_source.get("lower" if f == "lower_beam" else "upper")
            if len(z):
                ax.plot([], [], c="#00897b", lw=1.4, label="mask pixels cast on the plane"
                        + (" (set the edge)" if src == "pixels" else " (not used: LiDAR sees this edge)"))
            pct = "99th" if f == "lower_beam" else "1st"
            pct = f"{pct} percentile of the {'pixels' if src == 'pixels' else 'LiDAR points'}"
            axis = "bay z (m), up"
        how = "LiDAR floor plane at the opening" if d["pick"].startswith("F") else (
            pct if "beam" in f else f"{pct} percentile")
        ax.axvline(est, c="#d81b60", lw=1.6, label=f"estimated edge ({how})")
        ax.axvline(true, c="k", ls="--", lw=1.4, label="true edge")
        side = {"left_upright": "inner face", "right_upright": "inner face", "upper_beam": "underside",
                "lower_beam": "floor (LiDAR floor plane)" if d["pick"].startswith("F") else "top"}[f]
        ax.set_title(f"{f.replace('_', ' ')} ({d['pick']}): {d['on'].sum()} points on the mask, {out} outside the "
                     f"plotted range\n{side}: estimated - true = {(est - true) / IN:+.2f} in", fontsize=10)
        ax.set_xlabel(axis)
        ax.set_ylabel("LiDAR points")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper left")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("targets", nargs="+", help="<scene folder>:<bay>[,<bay>...]")
    ap.add_argument("--masks", choices=["vlm", "truth"], default="vlm")
    ap.add_argument("--answers", type=Path, help="reliability_sweep run folder with the saved GPT picks (--masks vlm)")
    ap.add_argument("--run")
    a = ap.parse_args()
    if a.masks == "vlm" and a.answers is None:
        ap.error("--masks vlm needs --answers")
    root = Path(__file__).resolve().parents[1]
    run = new_run(f"mask_points_{a.masks}", [__file__, root / "lidar_backend",
                                              root / "vlm_frontend/grid_viz.py", root / "vlm_frontend/main.py"], a.run)
    md = [f"# LiDAR points on the boundary masks (masks: {a.masks})\n",
          "Per mask: mask pixels; LiDAR points (reference scan) projecting onto it; of those, visible to the camera "
          "and hidden (z-buffer); visible points really on the picked field's true part (lidar_labels), and the "
          "rest by category; for uprights, visible points within the front-post band. Edge errors in inches "
          "(estimated - true; bottom excludes the 5 cm support clearance).\n"]
    for t in a.targets:
        scene_s, bays_s = t.rsplit(":", 1)
        scene, want = Path(scene_s), bays_s.split(",")
        sc = json.loads((scene / "scene.json").read_text())
        rgb, K, T = fe.load_scene(scene)
        ref = fe.load_scans(scene, sweep=False)[0]
        pts = ref.points
        hit, cat = point_truth(scene, sc)
        jobs = []
        for line in (scene.parent / "questions.jsonl").read_text().splitlines():
            q = json.loads(line)
            if q["scene"] == scene.name and q["bay_number"] in want and q["bay_number"] not in [j[0] for j in jobs]:
                jobs.append((q["bay_number"], q["bay_index"], q["level"]))
        for bay, bi, lv, query in bay_queries(scene, rgb, jobs, a.masks, a.answers):
            label = f"{scene.parent.name}/{scene.name} bay {bay} (level {lv})"
            if isinstance(query, str):
                print(f"{label}: {query}")
                md.append(f"## {label}\nno query: {query}\n")
                continue
            scores = None
            if a.masks == "vlm":
                scores = json.loads((a.answers / scene.parent.name / scene.name / f"bay{bay}.json").read_text())["scores"]
            A = analyse(scene, sc, rgb, K, T, pts, ref.origin, hit, cat, bay, bi, lv, query, scores)
            E = A["edges"]
            errs = ("  ".join(f"{k} {v:+.2f}" for k, v in E["err_in"].items()) + " in") if E else f"no box: {A['error']}"
            picks = "  ".join(f"{r['field'].split('_')[0]} {r['pick']} ({r['outcome']})" for r in A["rows"])
            draw(scene_out(run, scene) / f"bay{bay}.png", rgb, pts, A,
                 f"{label}   masks: {a.masks}   picks: {picks}\nedge errors: {errs}")
            plane = (f"front plane tilt {E['tilt_deg']:.1f} deg, behind the true face by "
                     f"{-E['plane_off_cm']['bottom']:.1f} cm (bottom) / {-E['plane_off_cm']['top']:.1f} cm (top)") if E else ""
            if A["cube"] is not None:
                draw_hist(scene_out(run, scene) / f"bay{bay}_hist.png", pts, A, f"{label}   masks: {a.masks}")
            md += [f"## {label}\n", f"picks: {picks}  \nedge errors: {errs}  \n{plane}\n",
                   "| mask | pick | true part | outcome | mask px | points on mask | visible | hidden | on true part | "
                   "elsewhere (by category) | front post |", "|---|---|---|---|---|---|---|---|---|---|---|"]
            for r in A["rows"]:
                md.append(f"| {r['field']} | {r['pick']} | {r['true_part']} | {r['outcome']} | {r['mask_px']} | "
                          f"{r['on_mask']} | {r['visible']} | {r['hidden']} | {r['right_part']} | "
                          f"{', '.join(f'{k} {v}' for k, v in r['wrong_by_cat'].items()) or '-'} | "
                          f"{r.get('front_post', '-')} |")
            md.append("")
            print(f"{label}: {errs}  {plane}", flush=True)
    (run / "summary.md").write_text("\n".join(md) + "\n")
    print(f"-> {run}")


if __name__ == "__main__":
    main()
