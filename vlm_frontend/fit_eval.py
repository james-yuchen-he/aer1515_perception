"""Score the LiDAR backend's fit check (clearance_check step 4) against the questions' true yes / no answers.

For each question in <dataset>/questions.jsonl ("can one more w x d x h load go in bay N?"), runs clearance_check
steps 1-3 (front plane, bay cube, occupancy grid) once per (scene, bay) and configuration, then fit_verdict for the
question's load. Each verdict is one of
    yes      fits, sure
    no       does not fit, sure
    unsure   hinges on UNKNOWN cells (or a height too close to call): the robot would look again
and is compared with the question's answer. Alongside, the same check on the true occupancy of the estimated cube's
cells (grid_viz.truth_grid: every truly empty cell FREE) separates fit-check / cube errors from occupancy-grid errors.

A configuration is <scans>:<grid>, as in grid_viz (ref = the scan taken with the image, sweep = + the sweep scans;
2d / 3d occupancy grid). Masks: --masks truth (true front-face masks) or --masks vlm --answers <reliability run>.

usage (from the project root):
    python vlm_frontend/fit_eval.py isaac_sim_scenes/firecode_rack_scenes_hard_25 isaac_sim_scenes/firecode_rack_scenes_hard
writes results/<date_time>_fit_eval_<masks>[_<tag>]/ (command.txt, rows.json, summary.md, <dataset>/<scene>/<question id>.png)
"""
import argparse, dataclasses, json, sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
import main as fe                                                                    # noqa: E402
import clearance_check as cc                                                         # noqa: E402
from grid_viz import GRIDS, SCANS, bay_queries, cube_errors, grid_rgb, truth_grid    # noqa: E402
from run_dir import new_run, scene_out                                               # noqa: E402

IN = 0.0254


def label(v) -> str:
    return "unsure" if not v.is_sure else "yes" if v.fits_additional else "no"


def draw(path: Path, grids: list, cube, q: dict, title: str):
    """Top-down grids (estimated per config, then truth), with the first sure (green) / possible (orange) footprint."""
    fig, axs = plt.subplots(1, len(grids), figsize=(5 * len(grids), 3.2), squeeze=False)
    w, d = q["load_in"][0] * IN, q["load_in"][1] * IN
    for ax, (name, grid, info, verdict) in zip(axs[0], grids):
        ext = [cube.lo[0], cube.hi[0], cube.lo[1], cube.hi[1]]
        ax.imshow(grid_rgb(grid=grid).transpose(1, 0, 2), origin="lower", extent=ext, interpolation="nearest")
        for key, col in (("maybe_corner", "orange"), ("sure_corner", "green")):
            c = info[key]
            if c is not None:
                ax.add_patch(Rectangle((c[0] - cc.FLUE_M, c[1]), w + 2 * cc.FLUE_M, d, fill=False, ec=col, ls=":", lw=1))
                ax.add_patch(Rectangle(tuple(c), w, d, fill=False, ec=col, lw=2))
        for x in (cube.lo[0] + cc.UPRIGHT_GAP_M, cube.hi[0] - cc.UPRIGHT_GAP_M):
            ax.axvline(x, color="tab:blue", lw=0.8, ls="--")
        ax.axhline(0.0, color="tab:red", lw=0.8)
        ax.set_title(f"{name}: {label(verdict)}  (sure {info['n_sure']}, possible {info['n_maybe']} corners)", fontsize=8)
        ax.set_xlabel("bay x (m)", fontsize=7); ax.set_ylabel("bay y (m)", fontsize=7); ax.tick_params(labelsize=6)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def summarize(rows, configs) -> list[str]:
    md = []
    for c in configs + ["truth_grid"]:
        rs = [r for r in rows if c in r["verdicts"]]
        err = sum(1 for r in rows if c not in r["verdicts"])
        md += [f"\n## {c}\n", f"{len(rs)} questions scored, {err} with no cube (backend error).\n",
               "| truth \\ verdict | yes | no | unsure |", "|---|---|---|---|"]
        for t in ("yes", "no"):
            cnt = Counter(r["verdicts"][c] for r in rs if r["answer"] == t)
            md.append(f"| {t} ({sum(cnt.values())}) | {cnt['yes']} | {cnt['no']} | {cnt['unsure']} |")
        wrong = [r for r in rs if r["verdicts"][c] in ("yes", "no") and r["verdicts"][c] != r["answer"]]
        sure = [r for r in rs if r["verdicts"][c] != "unsure"]
        md.append(f"\nSure answers: {len(sure)} / {len(rs)}, of which wrong: {len(wrong)}"
                  + (" (" + ", ".join(f"{r['id']} said {r['verdicts'][c]}, slack {r['slack_in']:+.1f} in" for r in wrong) + ")"
                     if wrong else ""))
        un = [r for r in rs if r["verdicts"][c] == "unsure"]
        if un:
            md.append("Unsure: " + ", ".join(f"{r['id']} ({r['answer']}, slack {r['slack_in']:+.1f})" for r in un))
    return md


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--configs", nargs="+", default=["ref:3d"])
    ap.add_argument("--masks", choices=["truth", "vlm"], default="truth")
    ap.add_argument("--answers", type=Path, help="reliability_sweep run folder with the saved GPT picks (--masks vlm)")
    ap.add_argument("--no_figs", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--run")
    a = ap.parse_args()
    if a.masks == "vlm" and a.answers is None:
        ap.error("--masks vlm needs --answers <reliability_sweep run folder>")

    qs, jobs = defaultdict(list), defaultdict(list)
    for d in map(Path, a.datasets):
        for line in (d / "questions.jsonl").read_text().splitlines():
            q = json.loads(line)
            if "bay_index" not in q:                                # older datasets: find the bay by its number
                sc = json.loads((d / q["scene"] / "scene.json").read_text())
                q["bay_index"] = next(b for b, bay in enumerate(sc["bays"])
                                      if str(bay["levels"][q["level"]].get("number")) == q["bay_number"])
            key = (q["bay_number"], q["bay_index"], q["level"])
            if key not in jobs[d / q["scene"]]:
                jobs[d / q["scene"]].append(key)
            qs[d / q["scene"], q["bay_number"]].append(q)

    root = Path(__file__).resolve().parents[1]
    run = new_run(f"fit_eval_{a.masks}" + (f"_{a.tag}" if a.tag else ""),
                  [__file__, root / "lidar_backend/clearance_check.py", root / "vlm_frontend/grid_viz.py"], a.run)
    rows = []
    for scene in sorted(jobs):
        sc = json.loads((scene / "scene.json").read_text())
        rgb, K, T = fe.load_scene(scene)
        sets = {"ref": fe.load_scans(scene, sweep=False)[0]}
        if any(c.startswith("sweep") for c in a.configs):
            sets["sweep"] = fe.load_scans(scene, True)[0]
        for bay, bi, lv, query in bay_queries(scene, rgb, jobs[scene], a.masks, a.answers):
            res = {}
            for c in a.configs:
                s_name, g_name = c.split(":")
                scans = sets[s_name]
                try:
                    if isinstance(query, str):
                        raise ValueError(query)
                    pts = np.concatenate([s.points for s in scans])
                    n, off, *_ = cc.estimate_front_plane(pts, K, T, query)
                    cube = cc.bay_cube(pts, K, T, query, n, off, np.array([s.origin for s in scans]))
                    if g_name == "3d":
                        acc = cc.OccupancyGrid3D(cube)
                        for scan in scans:
                            acc.add(scan)
                        res[c] = (cube, acc.grid)                     # grid per load height
                    else:
                        g2 = GRIDS[g_name](scans, cube)
                        res[c] = (cube, lambda z_top, g2=g2: g2)
                except ValueError as e:
                    print(f"{scene.parent.name}/{scene.name} bay {bay} [{c}]: {e}")
            for q in qs[scene, bay]:
                cargo = cc.CargoSpec(q["footprint"], *(x * IN for x in q["load_in"]))
                row = {k: q[k] for k in ("id", "answer", "category", "slack_in", "physical_in", "load_in")}
                row.update(dataset=scene.parent.name, verdicts={}, info={}, cube={})
                panels = []
                for c, (cube, grid_at) in res.items():
                    grid = grid_at(cc.load_top(cube, cargo))
                    v, info = cc.fit_verdict(grid, cube, cargo)
                    row["verdicts"][c], row["info"][c] = label(v), info
                    try:
                        row["cube"][c] = cube_errors(sc, bi, lv, cube)
                    except KeyError:
                        pass
                    panels.append((c, grid, info, v))
                if res:
                    cube, grid_at = next(iter(res.values()))
                    below = dataclasses.replace(cube, hi=np.r_[cube.hi[:2], min(cube.hi[2], cc.load_top(cube, cargo))])
                    tg = np.where(truth_grid(sc, below, grid_at(None).shape), cc.OCCUPIED, cc.FREE).astype(np.int8)
                    v, info = cc.fit_verdict(tg, cube, cargo)
                    row["verdicts"]["truth_grid"], row["info"]["truth_grid"] = label(v), info
                    panels.append(("true occupancy", tg, info, v))
                rows.append(row)
                print(f"{row['dataset']}/{q['id']}: answer {q['answer']} (slack {q['slack_in']:+.1f} in)  " +
                      "  ".join(f"[{c}] {x}" for c, x in row["verdicts"].items()), flush=True)
                if panels and not a.no_figs:
                    draw(scene_out(run, scene) / f"{q['id']}.png", panels, cube, q,
                         f"{row['dataset']}/{q['id']}: {q['load_in'][0]:.0f}x{q['load_in'][1]:.0f}x{q['load_in'][2]:.0f} in, "
                         f"answer {q['answer']} ({q['category']}, slack {q['slack_in']:+.1f} in)  masks: {a.masks}")

    (run / "rows.json").write_text(json.dumps(rows, indent=1))
    md = [f"# Fit check vs the true answers (masks: {a.masks})\n",
          "Verdicts: yes / no = sure; unsure = depends on UNKNOWN cells or a height within "
          f"{cc.HEIGHT_TOL_M * 100:.0f} cm of the opening. truth_grid = the same check on the true occupancy of the "
          "estimated cube's cells below the load's top. Slack = best gap - width - required NFPA clearances (positive: fits)."]
    md += summarize(rows, a.configs)
    (run / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
