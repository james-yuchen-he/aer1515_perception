"""Reliability sweep of the VLM front end (vlm_frontend/main.py) over every asked bay of one or more datasets.

Usage (dl conda env, from the project root; OPENAI_API_KEY in the environment):
    python vlm_frontend/reliability_sweep.py isaac_sim_scenes/firecode_rack_scenes_hard_25 \
        isaac_sim_scenes/firecode_rack_scenes_hard [--model gpt-6.1-terra] [--effort high] [--workers 6]
    python vlm_frontend/reliability_sweep.py <same datasets> --rescore results/<earlier run>   # reuse its answers

For each scene: SAM 3 masks + annotated image once (main.segment_parts / main.annotate). For each asked bay
(unique (scene, bay) in <dataset>/questions.jsonl): the VLM's selection (main.ask_vlm), then the LiDAR backend.

Each of the four selections is scored against the true front unit (front post of a frame, front beam of a shelf
level; see prompt_sweep.scene_truth):
    true bounds   left / right upright = frames upright_<b> / upright_<b+1>, ordered by image x of their projected
                  centres; upper beam = shelf_b<b>_<level>; lower beam = shelf_b<b>_<level-1>, or "floor" for a
                  floor-level bay (the true floor pixels: env/SM_floor and its decals in instance.npy)
    hit           a mask "hits" a unit if the unit has the largest overlap with the mask among the class's front
                  units and the overlap is >= HIT_SHARE of the mask's pixels
    outcome       correct      picked a mask that hits the true unit (or null when there is no true unit; for the
                               floor: a floor-class mask with >= HIT_SHARE of its pixels on the true floor)
                  merged       picked a mask that covers >= MERGED_COVER of the true unit but hits a neighbour:
                               one mask over collinear beams of adjacent bays (counted as correct: right beam,
                               same front plane)
                  wrong        picked a mask that does neither, or a mask when there is no true unit
                  missed       null although the true unit is visible
                  not_visible  true unit has < MIN_UNIT_PX visible front pixels (not scored)
    sam_has_it    some mask of the right class hits or covers the true unit (separates SAM misses from VLM misses)

Writes results/<date_time>_vlm_reliability/ with command.txt, per scene <dataset>/<scene>/annotated.png, per bay
<dataset>/<scene>/bay<NN>.json (answer, scores, backend outcome, raw response), summary.json and summary.md.
"""
import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import main as fe                                                                    # noqa: E402
from prompt_sweep import MIN_UNIT_PX, scene_truth                                    # noqa: E402
from run_dir import new_run, scene_out                                               # noqa: E402

HIT_SHARE = 0.3
MERGED_COVER = 0.5
OK = ("correct", "merged", "not_visible")
FIELDS = {"left_upright": "upright", "right_upright": "upright", "upper_beam": "beam", "lower_beam": "beam"}
CAT = {"upright": "rack_upright", "beam": "rack_beam"}


# ---------------------------------------------------------------------------------------------- truth
def true_bounds(scene: Path, bay_idx: int, level: int) -> dict:
    """True front-unit name per field (None = the bay has no such bound)."""
    sc = json.loads((scene / "scene.json").read_text())
    K, T = np.array(sc["camera"]["K"]), np.array(sc["camera"]["T_world_cam"])
    obj = {o["name"]: o for o in sc["objects"]}

    def image_x(frame):                                         # projected centre of the frame's lower piece
        c = np.array(obj[f"{frame}_0"]["center"])
        pc = (c - T[:3, 3]) @ T[:3, :3]
        return K[0, 0] * pc[0] / pc[2] + K[0, 2]

    left, right = sorted([f"upright_{bay_idx}", f"upright_{bay_idx + 1}"], key=image_x)
    return {"left_upright": left, "right_upright": right, "upper_beam": f"shelf_b{bay_idx}_{level}",
            "lower_beam": f"shelf_b{bay_idx}_{level - 1}" if level > 0 else "floor"}


def true_floor(scene: Path) -> np.ndarray:
    """(H, W) bool: pixels of the floor (env/SM_floor and its decals) in instance.npy."""
    names = json.loads((scene / "scene.json").read_text())["label_names"]
    ids = [i for i, n in enumerate(names) if n == "env/SM_floor" or n.startswith("env/SM_FloorDecal")]
    return np.isin(np.load(scene / "instance.npy"), ids)


def hit_unit(mask, unit_map, names):
    """Name of the front unit the mask hits, or None."""
    ids, n = np.unique(unit_map[mask], return_counts=True)
    keep = ids >= 0
    if not keep.any():
        return None
    ids, n = ids[keep], n[keep]
    k = n.argmax()
    return names[ids[k]] if n[k] >= HIT_SHARE * mask.sum() else None


def score_floor(tag, parts, floor):
    """Outcome of a lower-bound selection for a floor-level bay (floor: true floor pixels)."""
    by_tag = {p["tag"]: p for p in parts}
    on_floor = lambda p: p["cls"] == "floor" and (p["mask"] & floor).sum() >= HIT_SHARE * p["mask"].sum()  # noqa: E731
    sam_has_it = any(on_floor(p) for p in parts)
    if floor.sum() < MIN_UNIT_PX:
        outcome = "not_visible"
    elif tag is None:
        outcome = "missed"
    else:
        outcome = "correct" if on_floor(by_tag[tag]) else "wrong"
    return {"outcome": outcome, "sam_has_it": sam_has_it, "picked_hits": None if tag is None else
            ("floor" if on_floor(by_tag[tag]) else by_tag[tag]["cls"])}


def score_field(tag, truth_name, kind, parts, truth, floor=None):
    """Outcome of one selection, and whether SAM produced a mask hitting the true unit."""
    if truth_name == "floor":
        return score_floor(tag, parts, floor)
    pix_cat, front, units, unit_names = truth
    umap, names = units[CAT[kind]], unit_names[CAT[kind]]
    by_tag = {p["tag"]: p for p in parts}
    if truth_name is None:
        return {"outcome": "correct" if tag is None else "wrong", "sam_has_it": None, "picked_hits": None}
    unit = umap == names.index(truth_name) if truth_name in names else np.zeros_like(umap, bool)
    visible = unit.sum() >= MIN_UNIT_PX
    cover = lambda m: (m & unit).sum() / max(unit.sum(), 1)                     # noqa: E731
    sam_has_it = any(hit_unit(p["mask"], umap, names) == truth_name or cover(p["mask"]) >= MERGED_COVER
                     for p in parts if p["cls"] == kind)
    picked = None if tag is None else hit_unit(by_tag[tag]["mask"], umap, names)
    if not visible:
        outcome = "not_visible"
    elif tag is None:
        outcome = "missed"
    elif picked == truth_name:
        outcome = "correct"
    else:
        outcome = "merged" if cover(by_tag[tag]["mask"]) >= MERGED_COVER else "wrong"
    return {"outcome": outcome, "sam_has_it": sam_has_it, "picked_hits": picked,
            "picked_covers": None if tag is None else round(float(cover(by_tag[tag]["mask"])), 3)}


class _SavedResponse:
    """Stands in for an OpenAI response object when answers are reloaded from an earlier run."""
    def __init__(self, d):
        self.d = d

    def model_dump(self):
        return self.d


def saved_answer(path: Path):
    """(answer, text, logprobs, request, response) as returned by main.ask_vlm, from a saved bay<NN>.json."""
    if not path.exists():
        return FileNotFoundError(f"no saved answer {path}")
    d = json.loads(path.read_text())
    return d["answer"], d["answer_text"], None, None, _SavedResponse(d["response"])


# ---------------------------------------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--model", default="gpt-6.1-terra")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--detail", default="original")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--run", default=None)
    ap.add_argument("--rescore", default=None, help="earlier run folder: reuse its VLM answers instead of asking")
    a = ap.parse_args()
    run = new_run("vlm_reliability" + ("_rescore" if a.rescore else ""), [__file__, str(HERE / "main.py"), str(HERE / "prompt_sweep.py"),
                                      str(HERE.parent / "lidar_backend")], a.run)

    jobs = defaultdict(list)                                    # scene dir -> [(bay number, bay index, level)]
    for d in map(Path, a.datasets):
        seen = set()
        for line in (d / "questions.jsonl").read_text().splitlines():
            q = json.loads(line)
            key = (q["scene"], q["bay_number"])
            if key not in seen:
                seen.add(key)
                jobs[d / q["scene"]].append((q["bay_number"], q["bay_index"], q["level"]))

    # 1. SAM 3 + annotation, once per scene (GPU, sequential).
    scenes = {}
    for scene in sorted(jobs):
        rgb = np.array(Image.open(scene / "rgb.png").convert("RGB"))
        parts = fe.segment_parts(rgb)
        annotated = fe.annotate(rgb, parts)
        Image.fromarray(annotated).save(scene_out(run, scene) / "annotated.png")
        scenes[scene] = {"parts": parts, "annotated": annotated}
        print(f"segmented {scene}: {sum(p['cls'] == 'upright' for p in parts)} uprights, "
              f"{sum(p['cls'] == 'beam' for p in parts)} beams, {sum(p['cls'] == 'floor' for p in parts)} floor",
              flush=True)

    # 2. VLM selections (API, parallel).
    def ask(job):
        scene, (bay, _, _) = job
        for attempt in range(3):
            try:
                return fe.ask_vlm(scenes[scene]["annotated"], bay, scenes[scene]["parts"], a.model, a.effort,
                                  a.detail)
            except Exception as e:                              # noqa: BLE001 - retry any API error
                if attempt == 2:
                    return e
                time.sleep(5 * (attempt + 1))

    all_jobs = [(scene, j) for scene in sorted(jobs) for j in jobs[scene]]
    if a.rescore:
        answers = [saved_answer(Path(a.rescore) / scene.parent.name / scene.name / f"bay{bay}.json")
                   for scene, (bay, _, _) in all_jobs]
    else:
        with ThreadPoolExecutor(a.workers) as pool:
            answers = list(pool.map(ask, all_jobs))

    # 3. Score each selection and run the backend.
    rows = []
    for scene in sorted(jobs):
        truth = scene_truth(scene)
        floor = true_floor(scene)
        rgb, K, T_world_cam = fe.load_scene(scene)
        scans = fe.load_scans(scene)
        parts = scenes[scene]["parts"]
        by_tag = {p["tag"]: p for p in parts}
        for (sc, (bay, bay_idx, level)), ans in zip(all_jobs, answers):
            if sc != scene:
                continue
            row = {"dataset": scene.parent.name, "scene": scene.name, "bay": bay, "level": level}
            if isinstance(ans, Exception):
                row["error"] = f"{type(ans).__name__}: {ans}"
                rows.append(row)
                print(f"{scene.parent.name}/{scene.name} bay {bay}: VLM error {row['error']}")
                continue
            answer, text, logprobs, request, resp = ans
            tb = true_bounds(scene, bay_idx, level)
            row["answer"], row["truth"] = answer, tb
            row["scores"] = {f: score_field(answer[f], tb[f], kind, parts, truth, floor) for f, kind in FIELDS.items()}

            def boundary(f):
                tag = answer[f]
                return None if tag is None else fe.FrontBoundaryMask(
                    mask_ids=tag, masks_2d=by_tag[tag]["mask"], vlm_logprob=fe.field_logprob(text, logprobs, f),
                    is_floor=by_tag[tag]["cls"] == "floor")

            query = fe.BayCubeQuery(bay_id=str(bay), cargo=list(fe.STANDARD_PALLETS.values()),
                                    left_upright=boundary("left_upright"), right_upright=boundary("right_upright"),
                                    upper_bound=boundary("upper_beam"), lower_bound=boundary("lower_beam"))
            try:
                fe.check_clearance(fe.one_image_views(scans, K, T_world_cam, query), query.cargo)
                row["backend"] = "returned"
            except (NotImplementedError, ValueError) as e:
                row["backend"] = f"{type(e).__name__}: {e}"
            (scene_out(run, scene) / f"bay{bay}.json").write_text(json.dumps(
                {**row, "answer_text": text, "response": resp.model_dump()}, indent=1, default=str))
            rows.append(row)
            print(f"{scene.parent.name}/{scene.name} bay {bay} (level {level}): "
                  + "  ".join(f"{f}={answer[f]}:{row['scores'][f]['outcome']}" for f in FIELDS), flush=True)

    # 4. Summary.
    ok = [r for r in rows if "scores" in r]
    summary = {"model": a.model, "effort": a.effort, "bays": len(rows), "vlm_errors": len(rows) - len(ok),
               "prompts": {k: v["prompt"] for k, v in fe.PARTS.items()}, "fields": {}, "datasets": {}}
    for f in FIELDS:
        sc = [r["scores"][f] for r in ok]
        summary["fields"][f] = {"outcomes": dict(Counter(s["outcome"] for s in sc)),
                                "sam_missed_true_unit": sum(s["sam_has_it"] is False for s in sc
                                                            if s["outcome"] != "not_visible")}
    for ds in sorted({r["dataset"] for r in ok}):
        sel = [r for r in ok if r["dataset"] == ds]
        summary["datasets"][ds] = {
            "bays": len(sel),
            "all_four_correct": sum(all(r["scores"][f]["outcome"] in OK for f in FIELDS) for r in sel),
            "uprights_correct": sum(all(r["scores"][f]["outcome"] in OK
                                        for f in ("left_upright", "right_upright")) for r in sel),
            "beams_correct": sum(all(r["scores"][f]["outcome"] in OK
                                     for f in ("upper_beam", "lower_beam")) for r in sel),
            "backend_reached_not_implemented": sum(r["backend"].startswith("NotImplementedError") for r in sel)}
    summary["rows"] = rows
    (run / "summary.json").write_text(json.dumps(summary, indent=1, default=str))

    md = [f"# VLM front-end reliability: {a.model} (effort {a.effort}), prompts {summary['prompts']}\n",
          "| dataset | bays | all 4 correct | uprights correct | beams correct | backend reached step 2 |",
          "|---|---|---|---|---|---|"]
    md += [f"| {ds} | {v['bays']} | {v['all_four_correct']} | {v['uprights_correct']} | {v['beams_correct']} | "
           f"{v['backend_reached_not_implemented']} |" for ds, v in summary["datasets"].items()]
    md += ["\n| field | outcomes | SAM had no mask for the true unit |", "|---|---|---|"]
    md += [f"| {f} | {v['outcomes']} | {v['sam_missed_true_unit']} |" for f, v in summary["fields"].items()]
    md += ["\n| dataset | scene | bay | level | " + " | ".join(FIELDS) + " | backend |",
           "|---" * (len(FIELDS) + 5) + "|"]
    for r in rows:
        if "scores" not in r:
            md.append(f"| {r['dataset']} | {r['scene']} | {r['bay']} | {r['level']} | VLM error: {r['error']} |")
            continue
        cells = []
        for f in FIELDS:
            s = r["scores"][f]
            mark = {"correct": "ok", "merged": "ok (merged)", "wrong": "WRONG", "missed": "MISSED",
                    "not_visible": "n/v"}[s["outcome"]]
            note = "" if s["sam_has_it"] in (None, True) else " (no SAM mask)"
            cells.append(f"{r['answer'][f]} {mark}{note}")
        md.append(f"| {r['dataset']} | {r['scene']} | {r['bay']} | {r['level']} | " + " | ".join(cells)
                  + f" | {r['backend'].split(':')[0]} |")
    (run / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:3 + len(summary['datasets']) + 3 + len(FIELDS)]))
    print(f"wrote {run}")


if __name__ == "__main__":
    main()
