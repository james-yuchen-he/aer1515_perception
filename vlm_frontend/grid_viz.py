"""Visualize and score the LiDAR backend's top-down occupancy grid against the ground truth, one figure per asked bay.

For each unique (scene, bay) in <dataset>/questions.jsonl, runs clearance_check steps 1-3 (front plane, bay cube,
occupancy grid) once per configuration and draws, side by side:
    the RGB image cropped around the bay, with the estimated cube projected on it (front face solid, back dashed)
    one estimated grid per configuration: UNKNOWN grey, FREE white, OCCUPIED black
    the true grid, from scene.json: a cell is occupied if a non-rack object (box, pallet, sign) fills any part of
    the cell's column within the cube's height range
A configuration is <scans>:<grid>
    scans   ref    only the LiDAR scan taken with the image
            sweep  the reference scan + the stop-and-scan sweep across the bay (lidar_sweep.npz)
    grid    2d     clearance_check.occupancy_grid_2d (project, then trace)
            3d     clearance_check.occupancy_grid_3d (trace in voxels, then project)
Each configuration computes its own front plane and cube from its scans, as the pipeline does.
--pose_noise XY_M YAW_DEG perturbs the sweep poses (simulated odometry error, seeded by --seed); --register corrects
them by planar ICP onto the reference scan (main.load_scans).
The boundary masks come from either
    --masks truth           (default) the true front-face masks of the bay's uprights / beams (prompt_sweep.scene_truth),
                            which isolates the backend from front-end mistakes
    --masks vlm --answers <run folder>
                            the real front end: SAM 3 masks + the GPT picks saved by a reliability_sweep run (the scene's
                            image must be the one that run saw)

usage (from the project root):
    python vlm_frontend/grid_viz.py isaac_sim_scenes/firecode_rack_scenes_hard_25_sweep isaac_sim_scenes/firecode_rack_scenes_hard_sweep
writes results/<date_time>_grid_viz_<masks>[_<tag>]/ (command.txt, summary.json, summary.md,
<dataset>/<scene>/bay<NN>.png)
"""
import argparse, json, sys, time
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import main as fe                                                                    # noqa: E402
import clearance_check as cc                                                         # noqa: E402  (fe puts lidar_backend/ on the path)
from prompt_sweep import scene_truth                                                 # noqa: E402
from reliability_sweep import saved_answer, true_bounds, true_floor                  # noqa: E402
from run_dir import new_run, scene_out                                               # noqa: E402

FIELDS = {"left_upright": "rack_upright", "right_upright": "rack_upright",
          "upper_beam": "rack_beam", "lower_beam": "rack_beam"}
RACK = ("rack_beam", "rack_upright")           # the bay's own structure, not occupancy
GREY, WHITE, BLACK = "#bdbdbd", "#ffffff", "#222222"
CROP_MARGIN_PX = 60
IN = 0.0254
GRIDS = {"2d": cc.occupancy_grid_2d, "3d": cc.occupancy_grid_3d}
SCANS = {"ref": "1 scan", "sweep": "sweep"}


def bay_queries(scene: Path, rgb, jobs, mode: str, answers_run: Path | None):
    """(bay, bay_idx, level, BayCubeQuery or error string) for each asked bay of the scene."""
    if mode == "truth":
        _, _, units, names = scene_truth(scene)
    else:
        by_tag = {p["tag"]: p for p in fe.segment_parts(rgb)}
    for bay, bi, lv in jobs:
        if mode == "truth":
            tb = true_bounds(scene, bi, lv)
            masks = {f: None if tb[f] is None else ("floor", true_floor(scene)) if tb[f] == "floor"
                     else (tb[f], units[c] == names[c].index(tb[f])) for f, c in FIELDS.items()}
        else:
            ans = saved_answer(answers_run / scene.parent.name / scene.name / f"bay{bay}.json")
            if isinstance(ans, Exception):
                yield bay, bi, lv, f"{type(ans).__name__}: {ans}"
                continue
            masks = {f: None if ans[0][f] is None else (ans[0][f], by_tag[ans[0][f]]["mask"]) for f in FIELDS}
        floor_tags = {"floor"} | ({t for t, p in by_tag.items() if p["cls"] == "floor"} if mode != "truth" else set())
        b = {f: None if m is None else fe.FrontBoundaryMask(m[0], m[1], float("nan"), is_floor=m[0] in floor_tags)
             for f, m in masks.items()}
        yield bay, bi, lv, fe.BayCubeQuery(str(bay), [], b["left_upright"], b["right_upright"],
                                           b["upper_beam"], b["lower_beam"])


def to_world(cube, x, y, z):
    """Bay-frame coordinates (broadcastable arrays) -> world points (..., 3)."""
    x, y, z = np.broadcast_arrays(x, y, z)
    return x[..., None] * cube.x_axis + (y[..., None] - cube.plane_off) * cube.y_axis + z[..., None] * cube.z_axis


def truth_grid(sc: dict, cube, shape) -> np.ndarray:
    """True occupancy of the grid cells: a non-rack object overlaps the cell's column inside the cube."""
    x = cube.lo[0] + (np.arange(shape[0]) + 0.5) * cc.GRID_CELL_M
    y = cube.lo[1] + (np.arange(shape[1]) + 0.5) * cc.GRID_CELL_M
    X, Y = np.meshgrid(x, y, indexing="ij")
    lo_w, hi_w = to_world(cube, X, Y, cube.lo[2]), to_world(cube, X, Y, cube.hi[2])
    xy, z_lo, z_hi = (lo_w[..., :2] + hi_w[..., :2]) / 2, lo_w[..., 2], hi_w[..., 2]
    occ = np.zeros(shape, bool)
    for o in sc["objects"]:
        if o["category"] in RACK:
            continue
        R, c, h = np.array(o["R"]), np.array(o["center"]), np.array(o["size"]) / 2
        local = (xy - c[:2]) @ R[:2, :2]                          # yaw-only rotation (true for these objects)
        occ |= ((np.abs(local) <= h[:2]).all(-1) & (o["aabb_min"][2] < z_hi) & (o["aabb_max"][2] > z_lo))
    return occ


def cube_errors(sc: dict, bi: int, lv: int, cube) -> dict:
    """Cube edges vs the true opening, in inches (world y for left / right, world z at the front for bottom / top)."""
    bay, level = sc["bays"][bi], sc["bays"][bi]["levels"][lv]
    xm = (cube.lo[0] + cube.hi[0]) / 2
    ys = np.sort([to_world(cube, x, 0.0, (cube.lo[2] + cube.hi[2]) / 2)[1] for x in (cube.lo[0], cube.hi[0])])
    z_lo = to_world(cube, xm, 0.0, cube.lo[2] - cc.SUPPORT_CLEARANCE)[2]
    z_hi = to_world(cube, xm, 0.0, cube.hi[2] + cc.TOP_CLEARANCE)[2]
    return {"left_in": (ys[0] - bay["clear_y_range"][0]) / IN, "right_in": (ys[1] - bay["clear_y_range"][1]) / IN,
            "bottom_in": (z_lo - level["support_z"]) / IN, "top_in": (z_hi - level["beam_above_bottom_z"]) / IN}


def grid_stats(grid, truth) -> dict:
    occ, free, unk = grid == cc.OCCUPIED, grid == cc.FREE, grid == cc.UNKNOWN
    t, f = truth, ~truth
    n = lambda m: int(m.sum())                                                     # noqa: E731
    return {"true_occ_cells": n(t), "true_free_cells": n(f),
            "true_occ_as": {"occupied": n(t & occ), "free": n(t & free), "unknown": n(t & unk)},
            "true_free_as": {"occupied": n(f & occ), "free": n(f & free), "unknown": n(f & unk)}}


def cube_edges_px(cube, K, T):
    """Pixel polylines of the cube's front and back faces."""
    (x0, y0, z0), (x1, y1, z1) = cube.lo, cube.hi
    def face(y):
        x = np.array([x0, x1, x1, x0, x0]); z = np.array([z0, z0, z1, z1, z0])
        return cc.to_camera(T, K, to_world(cube, x, y, z))[0]
    return face(y0), face(y1)


def grid_rgb(grid=None, truth=None):
    img = np.ones((grid if grid is not None else truth).shape + (3,))
    if grid is not None:
        img[grid == cc.UNKNOWN] = matplotlib.colors.to_rgb(GREY)
        img[grid == cc.OCCUPIED] = matplotlib.colors.to_rgb(BLACK)
    else:
        img[truth] = matplotlib.colors.to_rgb(BLACK)
    return img


def pct(a, b):
    return f"{100 * a / max(b, 1):.0f}%"


def draw(path: Path, rgb, K, T, panels, truth, truth_cube, title):
    """panels: [(name, cube, grid, stats)]; the truth is drawn on truth_cube's cells."""
    front, back = cube_edges_px(truth_cube, K, T)
    allpx = np.vstack([front, back])
    H, W = rgb.shape[:2]
    u0, v0 = np.clip(allpx.min(0) - CROP_MARGIN_PX, 0, [W, H]).astype(int)
    u1, v1 = np.clip(allpx.max(0) + CROP_MARGIN_PX, 0, [W, H]).astype(int)

    n = len(panels) + 2
    fig = plt.figure(figsize=(4.6 * n, 4.6))
    gs = fig.add_gridspec(1, n, width_ratios=[1.1] + [1] * (n - 1), wspace=0.22)
    ax = fig.add_subplot(gs[0])
    ax.imshow(rgb[v0:v1, u0:u1], extent=(u0, u1, v1, v0))
    ax.plot(*back.T, "--", color="#00e5ff", lw=1.5)
    ax.plot(*front.T, "-", color="#00e5ff", lw=2)
    ax.set_title("RGB + estimated bay cube", fontsize=10)
    ax.axis("off")

    items = [(name, cube, grid_rgb(grid=g),
              f"truly occupied -> occ {pct(s['true_occ_as']['occupied'], s['true_occ_cells'])}, "
              f"free {pct(s['true_occ_as']['free'], s['true_occ_cells'])}, "
              f"unk {pct(s['true_occ_as']['unknown'], s['true_occ_cells'])}\n"
              f"truly free -> free {pct(s['true_free_as']['free'], s['true_free_cells'])}, "
              f"occ {pct(s['true_free_as']['occupied'], s['true_free_cells'])}, "
              f"unk {pct(s['true_free_as']['unknown'], s['true_free_cells'])}")
             for name, cube, g, s in panels]
    items.append(("ground truth", truth_cube, grid_rgb(truth=truth),
                  f"{pct(truth.sum(), truth.size)} of the cells occupied\n(boxes, pallets, signs)"))
    for k, (name, cube, img, note) in enumerate(items):
        a = fig.add_subplot(gs[k + 1])
        a.imshow(img.transpose(1, 0, 2), origin="lower", extent=(cube.lo[0], cube.hi[0], cube.lo[1], cube.hi[1]),
                 interpolation="nearest")
        a.axhline(0, ls=":", color="#d62728", lw=1)
        a.set_xlabel("x along the bay (m)"); a.set_ylabel("y into the shelf (m)")
        a.set_title(name, fontsize=10)
        a.text(0, -0.42, note, transform=a.transAxes, fontsize=8, va="top")
    fig.legend(handles=[Patch(fc=GREY, ec="k", label="unknown"), Patch(fc=WHITE, ec="k", label="free"),
                        Patch(fc=BLACK, ec="k", label="occupied"),
                        plt.Line2D([], [], ls=":", color="#d62728", label="front plane (beam face)")],
               loc="upper right", ncol=4, fontsize=8, frameon=False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    fig.savefig(path, dpi=90, bbox_inches="tight")
    plt.close(fig)


def summarize(rows, configs) -> list[str]:
    """Markdown tables: cell outcomes and cube edge errors per dataset and configuration."""
    md = []
    for ds in sorted({r["dataset"] for r in rows}):
        sel = [r for r in rows if r["dataset"] == ds]
        md += [f"\n## {ds} ({len(sel)} bays)\n",
               "| config | bays ok | truly occ: occ / free / unk | truly free: free / occ / unk | OCC precision | "
               "FREE precision | edge error median / max (in): left, right, bottom, top | s per bay |",
               "|---|---|---|---|---|---|---|---|"]
        for c in configs:
            ok = [r["configs"][c] for r in sel if "error" not in r["configs"].get(c, {"error": 1})]
            if not ok:
                md.append(f"| {c} | 0 | | | | | | |")
                continue
            T = {k: sum(s["true_occ_as"][k] for s in ok) for k in ("occupied", "free", "unknown")}
            F = {k: sum(s["true_free_as"][k] for s in ok) for k in ("occupied", "free", "unknown")}
            t, f = sum(T.values()), sum(F.values())
            edges = ", ".join(f"{np.median(np.abs([s['cube'][e] for s in ok])):.1f} / "
                              f"{np.max(np.abs([s['cube'][e] for s in ok])):.1f}"
                              for e in ("left_in", "right_in", "bottom_in", "top_in"))
            md.append(f"| {c} | {len(ok)} | {pct(T['occupied'], t)} / {pct(T['free'], t)} / {pct(T['unknown'], t)} | "
                      f"{pct(F['free'], f)} / {pct(F['occupied'], f)} / {pct(F['unknown'], f)} | "
                      f"{pct(T['occupied'], T['occupied'] + F['occupied'])} | {pct(F['free'], T['free'] + F['free'])} | "
                      f"{edges} | {np.median([s['sec'] for s in ok]):.2f} |")
    return md


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--configs", nargs="+", default=["ref:2d", "sweep:2d", "sweep:3d"])
    ap.add_argument("--masks", choices=["truth", "vlm"], default="truth")
    ap.add_argument("--answers", type=Path, help="reliability_sweep run folder with the saved GPT picks (--masks vlm)")
    ap.add_argument("--pose_noise", nargs=2, type=float, default=[0.0, 0.0], metavar=("XY_M", "YAW_DEG"))
    ap.add_argument("--register", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_figs", action="store_true")
    ap.add_argument("--tag", default="", help="suffix for the run folder name")
    ap.add_argument("--run")
    a = ap.parse_args()
    if a.masks == "vlm" and a.answers is None:
        ap.error("--masks vlm needs --answers <reliability_sweep run folder>")
    for c in a.configs:
        s, g = c.split(":")
        assert s in SCANS and g in GRIDS, c

    jobs = defaultdict(list)
    for d in map(Path, a.datasets):
        seen = set()
        for line in (d / "questions.jsonl").read_text().splitlines():
            q = json.loads(line)
            if (q["scene"], q["bay_number"]) not in seen:
                seen.add((q["scene"], q["bay_number"]))
                jobs[d / q["scene"]].append((q["bay_number"], q["bay_index"], q["level"]))

    root = Path(__file__).resolve().parents[1]
    run = new_run(f"grid_viz_{a.masks}" + (f"_{a.tag}" if a.tag else ""),
                  [__file__, root / "lidar_backend/clearance_check.py", root / "lidar_backend/scan_fusion.py",
                   root / "vlm_frontend/main.py"], a.run)
    rows, pose_log = [], []
    for scene in sorted(jobs):
        sc = json.loads((scene / "scene.json").read_text())
        rgb, K, T = fe.load_scene(scene)
        sets = {"ref": fe.load_scans(scene, sweep=False)[0]}
        if any(c.startswith("sweep") for c in a.configs):
            sets["sweep"], poses = fe.load_scans(scene, True, tuple(a.pose_noise), a.register, a.seed)
            if len(sets["sweep"]) == 1:
                sys.exit(f"{scene} has no lidar_sweep.npz")
            pose_log.append({"dataset": scene.parent.name, "scene": scene.name, "poses": poses})
        for bay, bi, lv, query in bay_queries(scene, rgb, jobs[scene], a.masks, a.answers):
            row = {"dataset": scene.parent.name, "scene": scene.name, "bay": bay, "level": lv, "configs": {}}
            panels, last = [], None
            for c in a.configs:
                s_name, g_name = c.split(":")
                scans = sets[s_name]
                t0 = time.time()
                try:
                    if isinstance(query, str):
                        raise ValueError(query)
                    pts = np.concatenate([s.points for s in scans])
                    n, off, *_ = cc.estimate_front_plane(pts, K, T, query)
                    cube = cc.bay_cube(pts, K, T, query, n, off, np.array([s.origin for s in scans]))
                    grid = GRIDS[g_name](scans, cube)
                except ValueError as e:
                    row["configs"][c] = {"error": str(e)}
                    print(f"{scene.parent.name}/{scene.name} bay {bay} [{c}]: {e}")
                    continue
                truth = truth_grid(sc, cube, grid.shape)
                stats = {**grid_stats(grid, truth), "cube": cube_errors(sc, bi, lv, cube), "n_scans": len(scans),
                         "sec": time.time() - t0}
                row["configs"][c] = stats
                panels.append((f"{SCANS[s_name]} ({len(scans)}), {g_name} grid", cube, grid, stats))
                last = (cube, truth)
            rows.append(row)
            if last is None:
                continue
            print(f"{scene.parent.name}/{scene.name} bay {bay}: " + "  ".join(
                f"[{c}] occ->free {pct(s['true_occ_as']['free'], s['true_occ_cells'])} "
                f"free->free {pct(s['true_free_as']['free'], s['true_free_cells'])}"
                for c, s in row["configs"].items() if "error" not in s), flush=True)
            if not a.no_figs:
                noise = (f"  pose noise {a.pose_noise[0] * 100:.0f} cm / {a.pose_noise[1]:.2f} deg"
                         + (" + ICP" if a.register else "")) if any(a.pose_noise) or a.register else ""
                draw(scene_out(run, scene) / f"bay{bay}.png", rgb, K, T, panels, last[1], last[0],
                     f"{scene.parent.name}/{scene.name}  bay {bay} (level {lv})  masks: {a.masks}{noise}")

    (run / "summary.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(a).items()}, "rows": rows,
                                                  "poses": pose_log}, indent=1))
    md = [f"# Occupancy grid vs ground truth (masks: {a.masks}, pose noise {a.pose_noise}, register {a.register})\n",
          "Cell outcomes are pooled over all bays. OCC precision = share of OCCUPIED cells truly occupied; FREE "
          "precision = share of FREE cells truly free. Edge errors: cube vs the true opening."]
    if pose_log:
        def err(key, f):
            v = [p[key][f] for s in pose_log for p in s["poses"] if key in p]
            return f"{np.median(np.abs(v)):.3f} / {np.max(np.abs(v)):.3f}" if v else "-"
        md.append(f"\nSweep pose error (median / max): odometry {err('odometry_error', 'trans_m')} m, "
                  f"{err('odometry_error', 'yaw_deg')} deg; after ICP {err('registered_error', 'trans_m')} m, "
                  f"{err('registered_error', 'yaw_deg')} deg")
    md += summarize(rows, a.configs)
    (run / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
