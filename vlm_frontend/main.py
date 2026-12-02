# Implementation note:
# the goal of this file is as follows:
# given a warehouse scene in rgb and the associated lidar point cloud, answer the question: find all the pallets from the list below that can fit into a certain bay (bay 34 for example)
# steps:
#   1. run SAM 3 with the prompt "shelf upright" to get the segmentation masks for uprights.
#   2. run SAM 3 with the prompt "shelf beam" to get the segmentation mask for horizontal beams. associate each mask with a name and overlay the original rgb image with the mask contour as well as the mask name.
#   3. pass the annotated image to GPT 6.1 terra to pick out the masks that belongs to the left, right, upper, and lower bound of the target bay and fill out the data structure outlined in the interface and call the lidar backend to get the clearance check result. do no more than this. the backend will probably give a not implemented value error. it's ok. stop here.
"""VLM front end: SAM 3 rack-part masks -> GPT bay-boundary selection -> LiDAR backend clearance check.

Every camera image is processed on its own: SAM 3 masks, then GPT picks the bay's boundary masks in that image, and
the LiDAR scan taken with the image is matched to those masks only (see lidar_backend/bay_cube.View). A multi-view
scene (view_<k>/) has one image per view; GPT may answer null in a non-reference view that does not show the bay.
Sweep scans have no image: they only feed the occupancy grid.

Usage (dl conda env, from the project root; OPENAI_API_KEY in the environment):
    python vlm_frontend/main.py isaac_sim_scenes/firecode_rack_scenes_hard_25/scene_002 --bay 34 \
        [--model gpt-6.1-terra] [--effort high] [--detail original] [--no_sweep]

Writes a new run folder results/<date_time>_vlm_frontend_bay<NN>/ with command.txt and, under <dataset>/<scene>/:
    <view>/annotated.png      RGB image with every mask's contour and name (U<k> upright, B<k> beam, F<k> floor)
    <view>/masks.npz          masks (N, H, W) bool, tags (N,), classes (N,), scores (N,)
    <view>/gpt_request.json   request sent to the VLM (image replaced by its path)
    <view>/gpt_response.json  raw VLM response
    result.json               per view, the selected masks with their mean token log-probabilities; the backend's
                              result or error, and its per-view edge estimates
<view> is "reference" for a single-image scene, view_<k> for a multi-view scene.
"""
import argparse
import base64
import functools
import io
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))                    # interface/, run_dir.py
sys.path.insert(0, str(ROOT / "lidar_backend"))  # clearance_check.py and its sibling imports
from clearance_check import View, bay_cube, check_clearance, estimate_front_plane, one_image_views  # noqa: E402
from scan_fusion import LidarScan, apply                                             # noqa: E402
from interface.interface import BayCubeQuery, CargoSpec, FrontBoundaryMask           # noqa: E402
from run_dir import new_run, scene_out                                               # noqa: E402

# Optional convenience presets for the front end. Not part of the contract:
# the backend accepts any CargoSpec, named or sized however the caller likes.
STANDARD_PALLETS: dict[str, CargoSpec] = {
    spec.name: spec
    for spec in (
        CargoSpec("GMA_40X48",      1.016, 1.219, 1.524),  # North American GMA (40" x 48" x 60")
        CargoSpec("HALF_24X40",     0.610, 1.016, 1.219),  # Half GMA / retail display (24" x 40" x 48")
        CargoSpec("SQUARE_42X42",   1.067, 1.067, 1.524),  # Beverage / paint (42" x 42" x 60")
        CargoSpec("SQUARE_48X48",   1.219, 1.219, 1.372),  # Chemical / drum (48" x 48" x 54")
        CargoSpec("BULK_45X48",     1.143, 1.219, 1.524),  # Automotive / bulk (45" x 48" x 60")
        CargoSpec("EURO_800X1200",  0.800, 1.200, 1.500),  # EPAL / EUR 1
        CargoSpec("ISO_1000X1200",  1.000, 1.200, 1.500),  # ISO / UK / EUR 2
        CargoSpec("ASIA_1100X1100", 1.100, 1.100, 1.500),  # Asian T11
    )
}

# Per rack-part kind: SAM 3 prompt, tag prefix, outline colour, and score cut. Prompts chosen with
# vlm_frontend/prompt_sweep.py (results/2026-11-28_144754_vlm_prompt_sweep, 16 scenes, cut 0.5): "horizontal beam"
# is the best colour-agnostic beam prompt (IoU>=0.5 match for 76 % of front beams; 88 % at cut 0.4);
# "perforated steel post" matches 94 % of front posts with 88 % pixel precision. "floor" (2026-11-29, 8 scenes of
# firecode_rack_scenes_hard / _hard_25, cut 0.5) gives one mask per image, IoU 0.95 with the true floor (incl. its
# decals), pixel precision 1.00; "warehouse floor", "concrete floor", "ground" and "floor surface" were no better.
PARTS = {
    "upright": {"prompt": "perforated steel post", "prefix": "U", "colour": "#1f77b4", "cut": 0.5},
    "beam":    {"prompt": "horizontal beam",       "prefix": "B", "colour": "#00e5ff", "cut": 0.5},
    "floor":   {"prompt": "floor",                 "prefix": "F", "colour": "#e040fb", "cut": 0.5},
}
TEXT_COLOUR = {"upright": "white", "beam": "black", "floor": "black"}
CONTOUR_PX = 3   # outline width

PROMPT = """The image is from a mobile robot's camera facing a warehouse pallet rack. Each rack part found by a \
segmentation model is outlined and named: "U<k>" is a vertical upright, "B<k>" is a horizontal beam, "F<k>" is \
the floor.
Every bay (one shelf opening between two uprights, from the surface its loads rest on up to the beam above) is \
labelled with a numbered sign on a beam: ▲ NN marks the bay above the sign, ▼ NN the bay below it.

For bay {bay}, pick the named masks that bound the bay's front face:
  - left_upright / right_upright: the uprights on the bay's left and right side, as seen in the image.
  - upper_beam: the beam along the top of the bay's opening.
  - lower_beam: the lower bound of the bay's opening: the beam the bay's loads rest on, or, if the bay rests on \
the floor, the floor mask (F<k>).
Use null only if the part is not outlined in the image."""

# Added for the non-reference views of a multi-view scene, which may not show the bay at all.
PROMPT_OTHER_VIEW = """
This image is one of several views of the rack. If bay {bay} is not in this image, or you can't tell which opening \
it is, answer null for every field."""


# ---------------------------------------------------------------------------------------------- scene I/O
def load_scene(scene: Path):
    """Return the RGB image, camera intrinsics K and camera pose T_world_cam."""
    sc = json.loads((scene / "scene.json").read_text())
    rgb = np.array(Image.open(scene / "rgb.png").convert("RGB"))
    return rgb, np.array(sc["camera"]["K"]), np.array(sc["camera"]["T_world_cam"])


def load_captures(scene: Path, sweep: bool = True) -> list[dict]:
    """Every robot stop of the scene, at its true pose: its LiDAR scan in the world (map) frame and, if one was taken
    with it, the image.

    Args:
        scene: Scene folder.
        sweep: Add the scene's other stops to the reference stop: the other views of a multi-view scene
               (view_<k>/, true poses from scene.json["views"]), or else the stop-and-scan sweep across the bay
               (lidar_sweep.npz, no images), if the scene has one.

    Returns:
        Per stop, a dict: name ("reference", "view_<k>" or "sweep_<k>"), reference (bool), scan (LidarScan), rgb
        ((H, W, 3) or None), K and T_world_cam (None without an image). The reference stop comes first.
    """
    sc = json.loads((scene / "scene.json").read_text())
    T_wl = np.array(sc["lidar"]["T_world_lidar"])
    rgb, K, T_wc = load_scene(scene)
    ref_name = next((v["dir"] for v in sc.get("views", []) if v["reference"]), "reference")
    ref_scan = LidarScan(apply(T_wl, np.load(scene / "lidar.npy")), T_wl[:3, 3])
    captures = [dict(name=ref_name, reference=True, scan=ref_scan, rgb=rgb, K=K, T_world_cam=T_wc)]
    path = scene / "lidar_sweep.npz"
    if sweep and "views" in sc:                     # multi-view scene: the other views, with their true poses
        extra = [dict(name=v["dir"], points=np.load(scene / v["dir"] / "lidar.npy"),
                      T=np.array(v["T_world_lidar"]), T_world_cam=np.array(v["T_world_cam"]),
                      rgb=np.array(Image.open(scene / v["dir"] / "rgb.png").convert("RGB")))
                 for v in sc["views"] if not v["reference"]]
    elif sweep and path.exists():
        z = np.load(path)
        extra = [dict(name=f"sweep_{k}", points=z["points"][z["scan"] == k], T=T, rgb=None, T_world_cam=None)
                 for k, T in enumerate(z["T_world_lidar"])]
    else:
        return captures
    for e in extra:
        T = e["T"]
        captures.append(dict(name=e["name"], reference=False,
                             scan=LidarScan(apply(T, e["points"].astype(np.float64)), T[:3, 3]), rgb=e["rgb"],
                             K=None if e["rgb"] is None else K, T_world_cam=e["T_world_cam"]))
    return captures


def load_scans(scene: Path, sweep: bool = True) -> list[LidarScan]:
    """The scans of load_captures: reference scan first, then the other views / the sweep scans left to right."""
    return [c["scan"] for c in load_captures(scene, sweep)]


# ---------------------------------------------------------------------------------------------- steps 1-2: SAM 3
@functools.cache
def load_sam3():
    """SAM 3 processor, model and device, loaded once per process."""
    import torch
    from transformers import Sam3Model, Sam3Processor

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = Sam3Processor.from_pretrained("facebook/sam3")
    return proc, Sam3Model.from_pretrained("facebook/sam3").to(dev).eval(), dev


def segment_parts(rgb: np.ndarray) -> list[dict]:
    """Run SAM 3 once per rack-part prompt and name the kept masks.

    Returns:
        One dict per kept mask: tag ("U0", "B3", "F0", ...), cls ("upright", "beam" or "floor"), score, mask (H, W)
        bool. Tags are numbered per class in descending score order.
    """
    import torch

    proc, model, dev = load_sam3()
    image = Image.fromarray(rgb)

    parts = []
    for kind, cfg in PARTS.items():
        inputs = proc(images=image, text=cfg["prompt"], return_tensors="pt").to(dev)
        with torch.no_grad():
            outputs = model(**inputs)
        r = proc.post_process_instance_segmentation(outputs, threshold=cfg["cut"], mask_threshold=0.5,
                                                    target_sizes=inputs.get("original_sizes").tolist())[0]
        masks = r["masks"].cpu().numpy().astype(bool)
        scores = r["scores"].float().cpu().numpy()
        kept = [k for k in np.argsort(-scores) if masks[k].any()]
        parts += [{"tag": f"{cfg['prefix']}{i}", "cls": kind, "score": float(scores[k]), "mask": masks[k]}
                  for i, k in enumerate(kept)]
    return parts


def annotate(rgb: np.ndarray, parts: list[dict]) -> np.ndarray:
    """Draw each mask's contour in its class colour and its tag at the mask's most interior pixel."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb

    out = rgb.astype(float) / 255
    for p in parts:
        edge = p["mask"] & ~ndimage.binary_erosion(p["mask"], iterations=CONTOUR_PX)
        out[edge] = to_rgb(PARTS[p["cls"]]["colour"])

    H, W = rgb.shape[:2]
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(out)
    ax.axis("off")
    for p in parts:
        dist = ndimage.distance_transform_edt(np.pad(p["mask"], 1))[1:-1, 1:-1]
        y, x = np.unravel_index(dist.argmax(), dist.shape)
        ax.text(x, y, p["tag"], fontsize=9, fontweight="bold", ha="center", va="center",
                color=TEXT_COLOUR[p["cls"]],
                bbox=dict(fc=PARTS[p["cls"]]["colour"], ec="none", pad=1.0, alpha=0.9))
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return img


# ---------------------------------------------------------------------------------------------- step 3: VLM
def answer_schema(parts: list[dict], uprights_optional: bool = False) -> dict:
    """Strict JSON schema whose fields can only name masks of the right class that exist in this scene (the lower
    bound may also be a floor mask). With uprights_optional, the uprights may be null too."""
    uprights = [p["tag"] for p in parts if p["cls"] == "upright"]
    beams = [p["tag"] for p in parts if p["cls"] == "beam"]
    floors = [p["tag"] for p in parts if p["cls"] == "floor"]
    beam_or_null = {"type": ["string", "null"], "enum": beams + [None]}
    lower_or_null = {"type": ["string", "null"], "enum": beams + floors + [None]}
    upright = ({"type": ["string", "null"], "enum": uprights + [None]} if uprights_optional
               else {"type": "string", "enum": uprights})
    return {"type": "object", "additionalProperties": False,
            "required": ["left_upright", "right_upright", "upper_beam", "lower_beam"],
            "properties": {"left_upright": upright, "right_upright": upright,
                           "upper_beam": beam_or_null, "lower_beam": lower_or_null}}


def ask_vlm(annotated: np.ndarray, bay: str, parts: list[dict], model: str, effort: str, detail: str,
            other_view: bool = False):
    """Ask the VLM which masks bound the bay. other_view: a non-reference view of a multi-view scene (the bay may not
    be in it: PROMPT_OTHER_VIEW is added and every field may be null).

    Returns:
        (answer dict, answer text, [(token, logprob)] or None, logged request, raw response)
    """
    from openai import BadRequestError, OpenAI

    buf = io.BytesIO()
    Image.fromarray(annotated).save(buf, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    prompt = PROMPT.format(bay=bay) + (PROMPT_OTHER_VIEW.format(bay=bay) if other_view else "")
    request = {
        "model": model, "reasoning": {"effort": effort}, "store": False,
        "input": [{"role": "user", "content": [{"type": "input_text", "text": prompt},
                                               {"type": "input_image", "image_url": url, "detail": detail}]}],
        "text": {"format": {"type": "json_schema", "name": "bay_bounds", "strict": True,
                            "schema": answer_schema(parts, uprights_optional=other_view)}},
        "include": ["message.output_text.logprobs"],
    }
    client = OpenAI()
    try:
        resp = client.responses.create(**request)
    except BadRequestError as e:                       # some models do not return logprobs
        if "logprob" not in str(e).lower():
            raise
        request.pop("include")
        resp = client.responses.create(**request)

    text_part = next(c for it in resp.output if it.type == "message" for c in it.content if c.type == "output_text")
    logprobs = [(t.token, t.logprob) for t in text_part.logprobs] if getattr(text_part, "logprobs", None) else None
    request["input"][0]["content"][1]["image_url"] = "<base64 PNG of annotated.png>"
    return json.loads(text_part.text), text_part.text, logprobs, request, resp


def field_logprob(text: str, logprobs, field: str) -> float:
    """Mean log-probability of the tokens that spell `field`'s value in the VLM's JSON answer (NaN if unavailable)."""
    if not logprobs:
        return math.nan
    m = re.search(rf'"{field}"\s*:\s*("[^"]*"|null)', text)
    if not m:
        return math.nan
    lo, hi = m.span(1)
    lps, pos = [], 0
    for tok, lp in logprobs:
        if pos < hi and pos + len(tok) > lo:
            lps.append(lp)
        pos += len(tok)
    return float(np.mean(lps)) if lps else math.nan


# ---------------------------------------------------------------------------------------------- driver
def pick_bay(capture: dict, bay: str, cargo: list[CargoSpec], model: str, effort: str, detail: str,
             out: Path) -> tuple[BayCubeQuery | None, dict]:
    """SAM 3 masks and the VLM's pick of the bay's boundary masks in one capture's image; files go to `out`.

    Returns:
        The query (None if the VLM found none of the bay's boundaries in this image), and the selection record:
        per field, the picked tag and its mean token log-probability, or None.
    """
    out.mkdir(parents=True, exist_ok=True)
    rgb = capture["rgb"]

    # Steps 1-2: SAM 3 masks, named and drawn.
    parts = segment_parts(rgb)
    annotated = annotate(rgb, parts)
    Image.fromarray(annotated).save(out / "annotated.png")
    np.savez_compressed(out / "masks.npz", masks=np.array([p["mask"] for p in parts]),
                        tags=[p["tag"] for p in parts], classes=[p["cls"] for p in parts],
                        scores=[p["score"] for p in parts])
    print(f"[{capture['name']}] masks: " + ", ".join(f"{p['tag']} ({p['score']:.2f})" for p in parts))

    # Step 3: VLM picks the bay's bounding masks.
    answer, text, logprobs, request, resp = ask_vlm(annotated, bay, parts, model, effort, detail,
                                                    other_view=not capture["reference"])
    (out / "gpt_request.json").write_text(json.dumps(request, indent=1))
    (out / "gpt_response.json").write_text(json.dumps(resp.model_dump(), indent=1, default=str))
    print(f"[{capture['name']}] {model} answer: {text}")

    by_tag = {p["tag"]: p for p in parts}

    def boundary(field: str):
        tag = answer[field]
        if tag is None:
            return None
        return FrontBoundaryMask(mask_ids=tag, masks_2d=by_tag[tag]["mask"],
                                 vlm_logprob=field_logprob(text, logprobs, field),
                                 is_floor=by_tag[tag]["cls"] == "floor")

    fields = {f: boundary(f) for f in ("left_upright", "right_upright", "upper_beam", "lower_beam")}
    selection = {f: None if m is None else {"tag": m.mask_ids, "vlm_logprob": m.vlm_logprob} for f, m in fields.items()}
    if all(m is None for m in fields.values()):
        return None, selection
    query = BayCubeQuery(bay_id=str(bay), cargo=cargo,
                         left_upright=fields["left_upright"], right_upright=fields["right_upright"],
                         upper_bound=fields["upper_beam"], lower_bound=fields["lower_beam"])
    return query, selection


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--bay", required=True, help="bay number printed on its sign, e.g. 34")
    ap.add_argument("--model", default="gpt-6.1-terra")
    ap.add_argument("--effort", default="high", help="reasoning effort")
    ap.add_argument("--detail", default="original", help="image detail: original, high, low, auto")
    ap.add_argument("--no_sweep", action="store_true",
                    help="use only the reference stop (its LiDAR scan and image): no other views, no sweep scans")
    ap.add_argument("--run", default=None)
    a = ap.parse_args()

    scene = Path(a.scene)
    run = new_run(f"vlm_frontend_bay{a.bay}", [__file__, str(ROOT / "lidar_backend"),
                                               str(ROOT / "interface" / "interface.py")], a.run)
    out = scene_out(run, scene)
    captures = load_captures(scene, not a.no_sweep)
    print(f"{len(captures)} stop(s), {sum(c['rgb'] is not None for c in captures)} with an image")
    cargo = list(STANDARD_PALLETS.values())

    # Front end, per image; stops without an image only add their scan.
    views, selections = [], {}
    for c in captures:
        if c["rgb"] is None:
            views.append(View(c["scan"]))
            continue
        query, selections[c["name"]] = pick_bay(c, a.bay, cargo, a.model, a.effort, a.detail, out / c["name"])
        views.append(View(c["scan"], c["K"], c["T_world_cam"], query))

    # LiDAR backend.
    try:
        cube = bay_cube(views, estimate_front_plane(views))
        verdicts = check_clearance(views, cargo)
        backend = {"result": {k: vars(v) for k, v in verdicts.items()},
                   "cube": {"lo": cube.lo.tolist(), "hi": cube.hi.tolist(), "edge_source": cube.edge_source,
                            "edge_estimates": cube.edge_estimates}}
    except (NotImplementedError, ValueError) as e:
        backend = {"error": f"{type(e).__name__}: {e}"}
    print("backend:", backend.get("result", backend.get("error")))

    (out / "result.json").write_text(json.dumps({
        "scene": str(scene), "bay": a.bay, "model": a.model, "cargo": [c.name for c in cargo],
        "selection": selections, "backend": backend}, indent=1))
    print(f"wrote {run}")


if __name__ == "__main__":
    main()
