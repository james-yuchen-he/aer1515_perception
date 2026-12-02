"""Compare SAM 3 text prompts for the bay boundaries the VLM front end needs: front beams and front upright posts.

Usage (dl conda env, from the project root):
    python vlm_frontend/prompt_sweep.py isaac_sim_scenes/firecode_rack_scenes_hard_25 isaac_sim_scenes/firecode_rack_scenes_hard
    python vlm_frontend/prompt_sweep.py --eval_only results/<run>          # re-score saved masks

Ground truth (scene.json, instance.npy, depth.npy) is coarse: a rack_beam object is one whole shelf level of one bay
(front beam + back beam + decking) and a rack_upright object is one frame piece (front post + back post + bracing).
The front end only wants the parts on the rack's aisle-facing front, so each pixel is back-projected with depth.npy
and called "front" if it lies within FRONT_BAND of its object's camera-side face along the rack-depth axis.
Front units: one per bay level (front beam) and one per frame (front post), kept if >= MIN_UNIT_PX pixels are visible.

Per prompt and score cut, over all scenes:
    masks          masks kept (score >= cut)
    on_target      share of masks with >= 50 % of their pixels in the target category
    px_prec        share of the masks' union in the target category (any part, front or back)
    front_prec     share of the masks' union on the target's front face
    cross          share of the masks' union in the other rack category (beam masks on uprights, or vice versa)
    recall         share of front units >= 50 % covered by on-target masks
    iou50          share of front units matched one-to-one by a mask with IoU >= 0.5 (one clean mask per unit)
    merged         share of on-target masks covering >= 20 % of two or more front units (e.g. spanning bays)

Writes results/<date_time>_vlm_prompt_sweep/ with command.txt, masks/<dataset>/<scene>/<prompt>.npz,
sweep.json, sweep.md (tables) and sheet_<target>_<scene>.png (each prompt's masks at cut 0.5 on one scene).
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_dir import find_scene, new_run                                              # noqa: E402

PROMPTS = {
    "rack_beam": ["shelf beam", "beam", "horizontal beam", "rack beam", "pallet rack beam", "load beam",
                  "orange beam", "orange horizontal beam", "orange steel beam", "steel beam", "crossbar",
                  "shelf edge", "shelf"],
    "rack_upright": ["shelf upright", "upright", "rack upright", "pallet rack upright", "upright post",
                     "vertical post", "vertical pillar", "steel column", "metal post", "perforated steel post",
                     "gray vertical beam", "rack frame"],
}
OTHER = {"rack_beam": "rack_upright", "rack_upright": "rack_beam"}
SAVE_CUT = 0.3            # masks saved at this score; the evaluation re-cuts them
CUTS = (0.3, 0.4, 0.5, 0.6)
FRONT_BAND = 0.12         # m: pixels this close to the object's camera-side face count as its front
RACK_DEPTH = 1.0668       # m: frame depth (42 in); identifies the rack-depth axis of each object
MIN_UNIT_PX = 300         # front units with fewer visible pixels are ignored
SHEET_CUT = 0.5


# ---------------------------------------------------------------------------------------------- ground truth
def scene_truth(scene: Path):
    """Per-pixel category, front-face flag, front-unit id (-1 = none) per rack category, and the unit names that
    the ids index (frame "upright_<k>" for uprights, shelf object "shelf_b<bay>_<level>" for beams)."""
    sc = json.loads((scene / "scene.json").read_text())
    inst, depth = np.load(scene / "instance.npy"), np.load(scene / "depth.npy")
    K, T = np.array(sc["camera"]["K"]), np.array(sc["camera"]["T_world_cam"])
    H, W = depth.shape
    v, u = np.mgrid[:H, :W]
    rays = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0], (v + 0.5 - K[1, 2]) / K[1, 1], np.ones((H, W))], -1)
    P = (rays * depth[..., None]) @ T[:3, :3].T + T[:3, 3]                      # z-depth -> world points

    names = sc["label_names"]
    obj = {o["name"]: o for o in sc["objects"]}
    cats = np.array([obj[n]["category"] if n in obj else ("building" if n.startswith("env/") else "other")
                     for n in names] + ["none"])
    pix_cat = cats[inst]
    front = np.zeros((H, W), bool)
    units = {c: np.full((H, W), -1, np.int32) for c in PROMPTS}
    unit_names = {c: [] for c in PROMPTS}
    for k, n in enumerate(names):
        o = obj.get(n)
        if o is None or o["category"] not in PROMPTS:
            continue
        m = inst == k
        if not m.any():
            continue
        R, c, size = np.array(o["R"]), np.array(o["center"]), np.array(o["size"])
        ax = int(np.argmin(np.abs(size - RACK_DEPTH)))                           # rack-depth axis of the object
        side = np.sign((T[:3, 3] - c) @ R[:, ax])                                # camera side of that axis
        local = (P[m] - c) @ R[:, ax] * side
        f = np.zeros((H, W), bool)
        f[m] = local > size[ax] / 2 - FRONT_BAND
        front |= f
        unit = re.sub(r"_\d+$", "", n) if o["category"] == "rack_upright" else n     # frame = both pieces
        lst = unit_names[o["category"]]
        if unit not in lst:
            lst.append(unit)
        units[o["category"]][f] = lst.index(unit)
    return pix_cat, front, units, unit_names


def score_prompt(masks, scores, cut, target, pix_cat, front, unit_map):
    """Raw counts for one prompt on one scene at one score cut (summed over scenes later)."""
    masks = masks[scores >= cut]
    tgt = pix_cat == target
    tgt_front = tgt & front
    ids, counts = np.unique(unit_map[unit_map >= 0], return_counts=True)
    unit_px = {int(i): unit_map == i for i, n in zip(ids, counts) if n >= MIN_UNIT_PX}
    r = defaultdict(int)
    r["masks"] = len(masks)
    r["units"] = len(unit_px)
    if not len(masks):
        return r
    union = masks.any(0)
    r["union_px"] = int(union.sum())
    r["tgt_px"] = int((union & tgt).sum())
    r["front_px"] = int((union & tgt_front).sum())
    r["cross_px"] = int((union & (pix_cat == OTHER[target])).sum())
    on = [m for m in masks if (m & tgt).sum() >= 0.5 * m.sum()]
    r["on_target"] = len(on)
    on_union = np.any(on, 0) if on else np.zeros_like(tgt)
    for u in unit_px.values():
        r["recall"] += int((u & on_union).sum() >= 0.5 * u.sum())
    r["merged"] = sum(sum((m & u).sum() >= 0.2 * u.sum() for u in unit_px.values()) >= 2 for m in on)
    if unit_px:                                                                  # greedy one-to-one IoU matching
        us = list(unit_px.values())
        iou = np.array([[(m & u).sum() / (m | u).sum() for u in us] for m in masks])
        used_m, used_u = set(), set()
        for i, j in sorted(np.ndindex(*iou.shape), key=lambda p: -iou[p]):
            if iou[i, j] >= 0.5 and i not in used_m and j not in used_u:
                used_m.add(i); used_u.add(j)
        r["iou50"] = len(used_u)
    return r


# ---------------------------------------------------------------------------------------------- SAM 3
def run_sam(scenes, out_dir: Path):
    import torch
    from transformers import Sam3Model, Sam3Processor

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = Sam3Processor.from_pretrained("facebook/sam3")
    model = Sam3Model.from_pretrained("facebook/sam3").to(dev).eval()
    for scene in scenes:
        image = Image.open(scene / "rgb.png").convert("RGB")
        d = out_dir / scene.parent.name / scene.name
        d.mkdir(parents=True, exist_ok=True)
        for prompt in (p for ps in PROMPTS.values() for p in ps):
            inputs = proc(images=image, text=prompt, return_tensors="pt").to(dev)
            with torch.no_grad():
                outputs = model(**inputs)
            r = proc.post_process_instance_segmentation(outputs, threshold=SAVE_CUT, mask_threshold=0.5,
                                                        target_sizes=inputs.get("original_sizes").tolist())[0]
            masks = r["masks"].cpu().numpy().astype(bool)
            scores = r["scores"].float().cpu().numpy()
            np.savez_compressed(d / f"{prompt.replace(' ', '_')}.npz", masks=masks, scores=scores, prompt=prompt)
        print(f"segmented {scene}", flush=True)


# ---------------------------------------------------------------------------------------------- report
def evaluate(run: Path):
    totals = {t: {p: {c: defaultdict(int) for c in CUTS} for p in ps} for t, ps in PROMPTS.items()}
    scene_dirs = sorted(run.glob("masks/*/scene_*"))
    for sdir in scene_dirs:
        pix_cat, front, units, _ = scene_truth(find_scene(sdir.parent.name, sdir.name))
        for target, prompts in PROMPTS.items():
            for p in prompts:
                d = np.load(sdir / f"{p.replace(' ', '_')}.npz")
                for c in CUTS:
                    for k, v in score_prompt(d["masks"], d["scores"], c, target, pix_cat, front, units[target]).items():
                        totals[target][p][c][k] += v

    def metrics(t):
        div = lambda a, b: round(a / b, 3) if b else None                        # noqa: E731
        return {"masks": t["masks"], "on_target": div(t["on_target"], t["masks"]),
                "px_prec": div(t["tgt_px"], t["union_px"]), "front_prec": div(t["front_px"], t["union_px"]),
                "cross": div(t["cross_px"], t["union_px"]), "recall": div(t["recall"], t["units"]),
                "iou50": div(t["iou50"], t["units"]), "merged": div(t["merged"], t["on_target"]),
                "units": t["units"]}

    summary = {t: {p: {str(c): metrics(totals[t][p][c]) for c in CUTS} for p in ps} for t, ps in PROMPTS.items()}
    (run / "sweep.json").write_text(json.dumps({"scenes": [str(s.relative_to(run / "masks")) for s in scene_dirs],
                                                "summary": summary}, indent=1))
    cols = ["masks", "on_target", "px_prec", "front_prec", "cross", "recall", "iou50", "merged"]
    md = [f"# SAM 3 prompt sweep ({len(scene_dirs)} scenes)\n"]
    for t in PROMPTS:
        for c in CUTS:
            rows = sorted(summary[t].items(), key=lambda kv: (-(kv[1][str(c)]["iou50"] or 0),
                                                              -(kv[1][str(c)]["recall"] or 0)))
            md += [f"\n## {t}, score >= {c} ({rows[0][1][str(c)]['units']} front units)\n",
                   "| prompt | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
            md += [f"| {p} | " + " | ".join("-" if m[str(c)][k] is None else str(m[str(c)][k]) for k in cols) + " |"
                   for p, m in rows]
    (run / "sweep.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def sheets(run: Path, scene_rel: str):
    """One image per target: every prompt's masks at SHEET_CUT on one scene."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ds, sc_name = scene_rel.split("/")
    img = np.array(Image.open(find_scene(ds, sc_name) / "rgb.png").convert("RGB")).astype(float) / 255
    for t, prompts in PROMPTS.items():
        n = len(prompts); cols = 4; rows = -(-n // cols)
        fig, axs = plt.subplots(rows, cols, figsize=(4.8 * cols, 3.8 * rows))
        for ax in axs.flat:
            ax.axis("off")
        for ax, p in zip(axs.flat, prompts):
            d = np.load(run / "masks" / ds / sc_name / f"{p.replace(' ', '_')}.npz")
            keep = d["scores"] >= SHEET_CUT
            ov = img * 0.5
            for k, m in enumerate(d["masks"][keep]):
                ov[m] = 0.4 * ov[m] + 0.6 * np.array(plt.cm.tab10(k % 10)[:3])
            ax.imshow(ov)
            ax.set_title(f"\"{p}\": {keep.sum()} mask(s) >= {SHEET_CUT}", fontsize=10)
        fig.suptitle(f"{scene_rel}: {t} prompts", fontsize=12)
        fig.tight_layout()
        fig.savefig(run / f"sheet_{t}_{ds}_{sc_name}.png", dpi=70)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*", help="dataset folders; every scene_* inside is used")
    ap.add_argument("--eval_only", default=None, help="existing sweep run folder to re-score")
    ap.add_argument("--sheet_scene", default="firecode_rack_scenes_hard_25/scene_002")
    a = ap.parse_args()
    if a.eval_only:
        run = Path(a.eval_only)
    else:
        run = new_run("vlm_prompt_sweep", [__file__])
        scenes = [s for d in a.datasets for s in sorted(Path(d).glob("scene_*")) if (s / "rgb.png").exists()]
        run_sam(scenes, run / "masks")
    evaluate(run)
    sheets(run, a.sheet_scene)
    print(f"wrote {run}")


if __name__ == "__main__":
    main()
