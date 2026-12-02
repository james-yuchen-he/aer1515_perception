# Implementation note:
# the goal of this file is as follows:
# given a warehouse scene in rgb and the associated lidar point cloud, answer the question: find all the pallets from the list below that can fit into a certain bay (bay 34 for example)
# steps:
#   1. run SAM 3 with the prompt "shelf upright" to get the segmentation masks for uprights.
#   2. run SAM 3 with the prompt "shelf beam" to get the segmentation mask for horizontal beams. associate each mask with a name and overlay the original rgb image with the mask contour as well as the mask name.
#   3. pass the annotated image to GPT 6.1 terra to pick out the masks that belongs to the left, right, upper, and lower bound of the target bay and fill out the data structure outlined in the interface and call the lidar backend to get the clearance check result. do no more than this. the backend will probably give a not implemented value error. it's ok. stop here.
"""VLM front end: SAM 3 rack-part masks -> GPT bay-boundary selection -> LiDAR backend clearance check.

Usage (dl conda env, from the project root; OPENAI_API_KEY in the environment):
    python vlm_frontend/main.py isaac_sim_scenes/firecode_rack_scenes_hard_25/scene_002 --bay 34 \
        [--model gpt-6.1-terra] [--effort high] [--detail original]

Writes a new run folder results/<date_time>_vlm_frontend_bay<NN>/ with command.txt and, under <dataset>/<scene>/:
    annotated.png     RGB image with every mask's contour and name (U<k> upright, B<k> beam, F<k> floor)
    masks.npz         masks (N, H, W) bool, tags (N,), classes (N,), scores (N,)
    gpt_request.json  request sent to the VLM (image replaced by its path)
    gpt_response.json raw VLM response
    result.json       selected masks with their mean token log-probabilities, and the backend's result or error
"""
import argparse
import base64
import functools
import io
import json
import math
import re
import sys
import zlib
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))                    # interface/, run_dir.py
sys.path.insert(0, str(ROOT / "lidar_backend"))  # clearance_check.py and its sibling imports
from clearance_check import check_clearance                                          # noqa: E402
from scan_fusion import LidarScan, PlanarICP, apply, perturb_pose                    # noqa: E402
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


# ---------------------------------------------------------------------------------------------- scene I/O
def load_scene(scene: Path):
    """Return the RGB image, camera intrinsics K and camera pose T_world_cam."""
    sc = json.loads((scene / "scene.json").read_text())
    rgb = np.array(Image.open(scene / "rgb.png").convert("RGB"))
    return rgb, np.array(sc["camera"]["K"]), np.array(sc["camera"]["T_world_cam"])


def load_scans(scene: Path, sweep: bool = True, pose_noise: tuple[float, float] = (0.0, 0.0),
               register: bool = False, seed: int = 0) -> tuple[list[LidarScan], list[dict]]:
    """LiDAR scans of the scene in the world (map) frame, each with its sensor origin.

    Args:
        scene:      Scene folder.
        sweep:      Add the scene's other scans to the reference scan taken with the image: the other views of a
                    multi-view scene (view_<k>/lidar.npy, true poses from scene.json["views"]), or else the
                    stop-and-scan sweep across the bay (lidar_sweep.npz), if the scene has one.
        pose_noise: (sigma_xy m, sigma_yaw deg) planar odometry error added to every sweep pose; the reference pose
                    is exact (it defines the map frame with the camera).
        register:   Correct the sweep poses by planar ICP onto the reference scan before use.
        seed:       Seed of the pose noise (combined with the scene's path, so scenes get different draws).

    Returns:
        scans: reference scan first, then the other views / the sweep scans left to right.
        poses: per sweep scan, the pose error used (vs the true pose): translation (m) and yaw (deg), and the ICP
               stats when registered.
    """
    sc = json.loads((scene / "scene.json").read_text())
    T_wl = np.array(sc["lidar"]["T_world_lidar"])
    ref = apply(T_wl, np.load(scene / "lidar.npy"))
    scans, poses = [LidarScan(ref, T_wl[:3, 3])], []
    path = scene / "lidar_sweep.npz"
    if sweep and "views" in sc:                     # multi-view scene: the other views' scans, with their true poses
        others = [v for v in sc["views"] if not v["reference"]]
        extra = [(np.load(scene / v["dir"] / "lidar.npy"), np.array(v["T_world_lidar"])) for v in others]
    elif sweep and path.exists():
        z = np.load(path)
        extra = [(z["points"][z["scan"] == k], T) for k, T in enumerate(z["T_world_lidar"])]
    else:
        return scans, poses
    rng = np.random.default_rng([seed, zlib.crc32(f"{scene.parent.name}/{scene.name}".encode())])
    icp = PlanarICP(ref) if register else None
    for pts, T_true in extra:
        pts = pts.astype(np.float64)
        T = perturb_pose(T_true, *pose_noise, rng) if any(pose_noise) else T_true
        info = {"odometry_error": pose_error(T, T_true)}
        if icp is not None:
            T, stats = icp.register(pts, T)
            info.update(registered_error=pose_error(T, T_true), icp=stats)
        poses.append(info)
        scans.append(LidarScan(apply(T, pts), T[:3, 3]))
    return scans, poses


def pose_error(T: np.ndarray, T_true: np.ndarray) -> dict:
    """Translation (m) and yaw (deg) error of a pose."""
    dR = T[:3, :3] @ T_true[:3, :3].T
    return {"trans_m": float(np.linalg.norm(T[:3, 3] - T_true[:3, 3])),
            "yaw_deg": float(np.degrees(np.arctan2(dR[1, 0], dR[0, 0])))}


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
def answer_schema(parts: list[dict]) -> dict:
    """Strict JSON schema whose fields can only name masks of the right class that exist in this scene (the lower
    bound may also be a floor mask)."""
    uprights = [p["tag"] for p in parts if p["cls"] == "upright"]
    beams = [p["tag"] for p in parts if p["cls"] == "beam"]
    floors = [p["tag"] for p in parts if p["cls"] == "floor"]
    beam_or_null = {"type": ["string", "null"], "enum": beams + [None]}
    lower_or_null = {"type": ["string", "null"], "enum": beams + floors + [None]}
    return {"type": "object", "additionalProperties": False,
            "required": ["left_upright", "right_upright", "upper_beam", "lower_beam"],
            "properties": {"left_upright": {"type": "string", "enum": uprights},
                           "right_upright": {"type": "string", "enum": uprights},
                           "upper_beam": beam_or_null, "lower_beam": lower_or_null}}


def ask_vlm(annotated: np.ndarray, bay: str, parts: list[dict], model: str, effort: str, detail: str):
    """Ask the VLM which masks bound the bay.

    Returns:
        (answer dict, answer text, [(token, logprob)] or None, logged request, raw response)
    """
    from openai import BadRequestError, OpenAI

    buf = io.BytesIO()
    Image.fromarray(annotated).save(buf, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    request = {
        "model": model, "reasoning": {"effort": effort}, "store": False,
        "input": [{"role": "user", "content": [{"type": "input_text", "text": PROMPT.format(bay=bay)},
                                               {"type": "input_image", "image_url": url, "detail": detail}]}],
        "text": {"format": {"type": "json_schema", "name": "bay_bounds", "strict": True,
                            "schema": answer_schema(parts)}},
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
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--bay", required=True, help="bay number printed on its sign, e.g. 34")
    ap.add_argument("--model", default="gpt-6.1-terra")
    ap.add_argument("--effort", default="high", help="reasoning effort")
    ap.add_argument("--detail", default="original", help="image detail: original, high, low, auto")
    ap.add_argument("--no_sweep", action="store_true", help="use only the LiDAR scan taken with the image")
    ap.add_argument("--pose_noise", nargs=2, type=float, default=[0.0, 0.0], metavar=("XY_M", "YAW_DEG"),
                    help="simulated odometry error on the sweep poses")
    ap.add_argument("--register", action="store_true", help="correct the sweep poses by ICP onto the reference scan")
    ap.add_argument("--run", default=None)
    a = ap.parse_args()

    scene = Path(a.scene)
    run = new_run(f"vlm_frontend_bay{a.bay}", [__file__, str(ROOT / "lidar_backend" / "clearance_check.py"),
                                               str(ROOT / "interface" / "interface.py")], a.run)
    out = scene_out(run, scene)
    rgb, K, T_world_cam = load_scene(scene)
    scans, _ = load_scans(scene, not a.no_sweep, tuple(a.pose_noise), a.register)
    print(f"LiDAR: {len(scans)} scan(s)")

    # Steps 1-2: SAM 3 masks, named and drawn.
    parts = segment_parts(rgb)
    annotated = annotate(rgb, parts)
    Image.fromarray(annotated).save(out / "annotated.png")
    np.savez_compressed(out / "masks.npz", masks=np.array([p["mask"] for p in parts]),
                        tags=[p["tag"] for p in parts], classes=[p["cls"] for p in parts],
                        scores=[p["score"] for p in parts])
    print("masks: " + ", ".join(f"{p['tag']} ({p['score']:.2f})" for p in parts))

    # Step 3: VLM picks the bay's bounding masks.
    answer, text, logprobs, request, resp = ask_vlm(annotated, a.bay, parts, a.model, a.effort, a.detail)
    (out / "gpt_request.json").write_text(json.dumps(request, indent=1))
    (out / "gpt_response.json").write_text(json.dumps(resp.model_dump(), indent=1, default=str))
    print(f"{a.model} answer: {text}")

    by_tag = {p["tag"]: p for p in parts}

    def boundary(field: str):
        tag = answer[field]
        if tag is None:
            return None
        return FrontBoundaryMask(mask_ids=tag, masks_2d=by_tag[tag]["mask"],
                                 vlm_logprob=field_logprob(text, logprobs, field),
                                 is_floor=by_tag[tag]["cls"] == "floor")

    query = BayCubeQuery(bay_id=str(a.bay), cargo=list(STANDARD_PALLETS.values()),
                         left_upright=boundary("left_upright"), right_upright=boundary("right_upright"),
                         upper_bound=boundary("upper_beam"), lower_bound=boundary("lower_beam"))

    # LiDAR backend.
    try:
        verdicts = check_clearance(scans, rgb, K, T_world_cam, query)
        backend = {"result": {k: vars(v) for k, v in verdicts.items()}}
    except (NotImplementedError, ValueError) as e:
        backend = {"error": f"{type(e).__name__}: {e}"}
    print("backend:", backend)

    fields = {"left_upright": query.left_upright, "right_upright": query.right_upright,
              "upper_beam": query.upper_bound, "lower_beam": query.lower_bound}
    (out / "result.json").write_text(json.dumps({
        "scene": str(scene), "bay": a.bay, "model": a.model, "cargo": [c.name for c in query.cargo],
        "selection": {k: None if v is None else {"tag": v.mask_ids, "vlm_logprob": v.vlm_logprob}
                      for k, v in fields.items()},
        "backend": backend}, indent=1))
    print(f"wrote {run}")


if __name__ == "__main__":
    main()
