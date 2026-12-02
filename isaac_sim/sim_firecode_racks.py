"""Pallet-rack scenes for NFPA 13 clearance questions: "can one more pallet load of this size go on this level of the
bay without violating the fire code?". Some questions are traps: the load physically fits, but a flue or upright
clearance would be a few inches short.

    cd isaac_sim && env/bin/python sim_firecode_racks.py --n 4 --seed 0     # -> ../isaac_sim_scenes/firecode_rack_scenes/
    cd isaac_sim && env/bin/python sim_firecode_racks.py --scene 2          # redo one scene (log on stdout)
    python3 isaac_sim/sim_firecode_racks.py --plan_only                     # print the plans (no Isaac)

Design (planning in inches; the stage is in metres, z up, floor z = 0):
- Rack against the west wall of NVIDIA's Simple_Warehouse room, facing +x: 3 bays x 3 levels (floor, first beam,
  second beam; a third beam caps the top level), 42 in deep frames (standard US). Beam lengths = clear width between
  upright faces, standard US: the target (middle) bay of scene i is BEAMS_IN[i % 4] = 96 / 108 / 120 / 144 in; the
  neighbour bays are random standard lengths.
- Pallets: standard North American footprints (PALLETS), each placed with either side along the beam, centred in
  depth (a 48 in deep pallet overhangs the 42 in frame by 3 in front and back). 80 % carry boxes flush with the
  pallet's edges, so a load's footprint = its pallet's footprint.
- Fire code (NFPA 13 transverse flues): every load sits >= 6 in from the next load along the beam and >= 3 in from an
  upright. Every placed load complies by construction (checked on the built scene).
- Question for one level of the target bay: pallet load w (along the beam) x d (into the rack) x h (tall), all
  integers in inches; h always clears the beam above by >= 6 in. A gap of length G between bodies needs
  G >= w + req, req = 6 per neighbouring load + 3 per neighbouring upright (9 at an end, 12 between loads, 6 in an
  empty level). slack = max over gaps (G - w - req); physical = max over gaps (G - w). Categories:
    fits             slack >= +1.5 in                              answer yes
    code_trick       -4.5 <= slack <= -1.5 and physical >= +2 in   answer no (fits physically, violates the code)
    code_violation   slack < -4.5 and physical >= +2 in            answer no
    no_physical      physical <= -2 in                             answer no
  Anything else is too close to a threshold and never asked. Each target level is designed around one free gap
  for one category (scene: fits + code_trick + one more); up to 2 more questions per level use other standard
  footprints that land cleanly in another category.
- Robot: Nova Carter + mast facing the target bay squarely from 3.0-4.0 m; camera 1.0 m, 90 deg HFOV, 1280x960,
  pitched up 12 deg; RTX Ouster OS0-128 LiDAR 25 cm above it.
- Sweep (--sweep): after the reference capture, the robot drives across the aimed bay from left to right (-y to +y,
  as seen from the aisle) on a line parallel to the rack face at the reference LiDAR's distance from it (or
  --sweep_dist), facing its direction of travel, and stops every --sweep_step m for one LiDAR scan, from --sweep_margin
  m before the bay's left upright to --sweep_margin m past its right one. Saved as lidar_sweep.npz (points in each
  scan's LiDAR frame, scan index, labels, true poses T_world_lidar) and scene.json["lidar_sweep"].
- Multi-view (--views A1 A2 ...): one capture per angle off the aimed bay's face normal (+ = robot on the +y side),
  each from its own --dist draw, camera aimed at the bay's centre. Every view has view_<k>/ with rgb.png, depth.npy,
  instance.npy, lidar.npy (LiDAR frame), lidar_labels.npy; the reference view (closest to square) is linked at the
  scene's top level and is scene.json's camera / lidar / robot, so single-view tools work unchanged. True poses per
  view (T_world_base / cam / lidar, T_base_cam / lidar) and the relative transforms between views (T_a_b: p_a = T_a_b p_b
  for base / cam / lidar frames) are in scene.json["views"] / ["view_transforms"] and poses.json. Questions list the
  views with their visibility flags (q["views"]).
- Variety: --beams L1 L2 ... gives every bay of a scene one beam length drawn from the list; --level_pitch MIN MAX
  draws the beam spacing (2 in steps); --rack_style random draws per scene NVIDIA's rack assets as authored, the same
  assets recoloured (posts / lacing, beams), or a built box-beam rack (square posts, lacing, box beams, wire or no
  decking) in random colours, and hangs the bay signs from the beam tops; --pallet_assets draws SM_PaletteA_01 / _02
  per load. Appearance draws use their own random stream, so plans and questions do not depend on them.
- Live (--live, started by teleop_rack.py): after building and saving the scene, open the GUI and hand over to
  teleop_rack.run (keyboard driving, LiDAR mapping, bay occupancy grids).
Output per scene: rgb.png, depth.npy, instance.npy, lidar.npy, lidar_labels.npy, scene.json (bays, levels, loads,
gaps, questions, objects, poses), questions.json, overview.png, preview.png; dataset: questions.jsonl,
questions_review.md, overview.png.
"""
import argparse, json, os, re, sys, time
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=4)
ap.add_argument("--start", type=int, default=0, help="first scene index to render (add scenes to a dataset)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "isaac_sim_scenes" / "firecode_rack_scenes"))
ap.add_argument("--scene", type=int, default=None, help="generate only this scene index (used internally)")
ap.add_argument("--plan_only", action="store_true", help="print the plans (no Isaac) and exit")
ap.add_argument("--oblique", nargs=2, type=float, default=None, metavar=("MIN", "MAX"),
                help="view the target bay from MIN-MAX deg off its face normal (random side) instead of squarely")
ap.add_argument("--margin", type=float, default=None,
                help="tight mode: loads that fit clear the code by exactly MARGIN in, loads that do not miss it by exactly "
                     "MARGIN in (and still fit physically); categories fits / code_trick only")
ap.add_argument("--margins", nargs=2, type=float, default=None, metavar=("FLUE", "UPRIGHT"),
                help="tight mode with a margin per gap: a free gap between two loads clears / misses the code by "
                     "exactly FLUE in, a gap next to an upright by exactly UPRIGHT in (overrides --margin)")
ap.add_argument("--bulge", action="store_true",
                help="cargo overhangs its pallet along the beam (1.5-3 in into the designed free gap, sometimes "
                     "1-2.5 in elsewhere); clearances are measured from the cargo; every pallet carries cargo")
ap.add_argument("--ask", choices=["target", "far_top"], default="target",
                help="target: all levels of the middle bay; far_top: the camera aims at the end bay farthest from "
                     "the robot (needs --oblique) and the questions cover its 3 levels + the middle bay's top level")
ap.add_argument("--dist", nargs=2, type=float, default=[3.0, 4.0], metavar=("MIN", "MAX"),
                help="camera distance (m) to the aimed bay's centre on the rack face")
ap.add_argument("--sign_scale", type=float, default=1.0, help="scale the bay signs (and their spacing)")
ap.add_argument("--yaw", nargs=2, type=float, default=None, metavar=("MIN", "MAX"),
                help="rotate every load (pallet + cargo) about its centre by MIN-MAX deg, random sign; clearances use "
                     "the rotated load's extent along the beam")
ap.add_argument("--sweep", action="store_true",
                help="also drive across the aimed bay and save one LiDAR scan per stop (lidar_sweep.npz)")
ap.add_argument("--sweep_step", type=float, default=0.5, help="distance between sweep stops (m)")
ap.add_argument("--sweep_margin", type=float, default=1.0,
                help="the sweep starts / ends this far beyond the aimed bay's uprights (m)")
ap.add_argument("--live", default=None, metavar="JSON",
                help="(used by teleop_rack.py) open the GUI and drive the robot with the keyboard after building the "
                     "scene; JSON = teleop options")
ap.add_argument("--sweep_dist", type=float, default=None,
                help="LiDAR distance to the rack face during the sweep (m); default: the reference LiDAR's distance")
ap.add_argument("--views", nargs="+", type=float, default=None, metavar="DEG",
                help="capture one view per angle (deg off the aimed bay's face normal, + = robot on the +y side), "
                     "e.g. -25 0 25, each at its own --dist; files per view in view_<k>/ (k = 1, 2, ...); the reference "
                     "view (the one closest to 0 deg) is also linked at the scene's top level and is scene.json's "
                     "camera / lidar. Overrides --oblique")
ap.add_argument("--beams", nargs="+", type=int, default=None, metavar="IN",
                help="one beam length per scene, drawn from these (in): every bay of the scene alike")
ap.add_argument("--level_pitch", nargs=2, type=int, default=None, metavar=("MIN", "MAX"),
                help="beam spacing per scene (in, drawn in 2 in steps): beams at 1, 2, 3 x the pitch "
                     "(default: 1.35 / 2.75 / 4.15 m)")
ap.add_argument("--rack_style", choices=["asset", "random"], default="asset",
                help="asset: NVIDIA's rack frame + shelf as authored. random: per scene the assets as authored, the "
                     "assets recoloured, or a built box-beam rack (wire or no decking), random colours; bay signs then "
                     "hang from the beam top")
ap.add_argument("--pallet_assets", action="store_true", help="pallet mesh per load: SM_PaletteA_01 or SM_PaletteA_02")
args = ap.parse_args()
if args.views:
    args.oblique = None
MARGINS = args.margins
TIGHT = MARGINS[1] if MARGINS else args.margin                       # truthy in any tight mode
if args.ask == "far_top":
    assert args.oblique, "--ask far_top needs --oblique"


def margin_of(between):
    """Designed |slack| of a question whose best gap is of this type (tight modes)."""
    if MARGINS:
        return MARGINS[1] if "upright" in between else MARGINS[0]
    return TIGHT

IN = 0.0254
FLUE_IN, UPRIGHT_IN = 6.0, 3.0                                       # NFPA 13 transverse flue; load-to-upright
BEAMS_IN = [96, 108, 120, 144]                                       # standard US beam lengths (clear opening)
FRAME_DEPTH_IN = 42
DECK_IN = 5.5                                                        # pallet height (GMA stringer pallet)
PALLETS = [("48x40 GMA", 48, 40), ("42x42", 42, 42), ("48x48", 48, 48), ("40x40", 40, 40), ("48x42", 48, 42),
           ("48x45", 48, 45), ("44x44", 44, 44), ("36x36", 36, 36), ("48x36", 48, 36)]   # North American standards
FOOTPRINTS = [dict(name=n, w=float(b), d=float(a)) for n, a, b in PALLETS] + \
             [dict(name=n, w=float(a), d=float(b)) for n, a, b in PALLETS if a != b]     # w along the beam, d deep
N_BAYS, TARGET_BAY = 3, 1
SUPPORTS = [0.0, 1.35, 2.75]                                         # nominal level heights (m); measured later
SHELF_Z = [1.35, 2.75, 4.15]
LEVEL_NAMES = ["bottom level (on the floor)", "middle level (on the first beam)", "top level (on the second beam)"]
ANSWER = {"fits": "yes", "code_trick": "no", "code_violation": "no", "no_physical": "no"}


# ---------------------------------------------------------------- planning (pure python, inches)
def level_gaps(pallets, B):
    """Gaps along a level of clear width B: each with its length and the clearance a new load there needs."""
    out, y, left_up = [], 0.0, True
    for p in sorted(pallets, key=lambda p: p["y0"]):
        out.append(dict(y0=y, y1=p["y0"], len=p["y0"] - y, req=(UPRIGHT_IN if left_up else FLUE_IN) + FLUE_IN,
                        between="upright-load" if left_up else "load-load"))
        y, left_up = p["y1"], False
    out.append(dict(y0=y, y1=B, len=B - y, req=(UPRIGHT_IN if left_up else FLUE_IN) + UPRIGHT_IN,
                    between="upright-upright" if left_up else "load-upright"))
    return out


def compliant(gaps):
    """Every existing load >= 3 in from an upright and >= 6 in from the next load."""
    return all(g["len"] >= (FLUE_IN if g["between"] == "load-load" else UPRIGHT_IN) - 1e-6
               for g in gaps if g["between"] != "upright-upright")


def classify(gaps, w):
    slack = [g["len"] - w - g["req"] for g in gaps]; phys = [g["len"] - w for g in gaps]
    s, p, j = max(slack), max(phys), int(np.argmax(slack))
    dz = (min(MARGINS) if MARGINS else TIGHT) / 2 if TIGHT else 1.5  # no question within dz of the threshold
    if s >= dz:
        c = "fits"
    elif p <= -2.0:
        c = "no_physical"
    elif s <= -dz and p >= 2.0:
        c = "code_trick" if s >= -4.5 else "code_violation"
    else:
        c = None
    return c, s, p, j


def plan_level(rng, B, cat):
    """Loads on one level, built around one free gap that puts a random standard footprint in category `cat`."""
    for _ in range(50000):
        q = FOOTPRINTS[int(rng.integers(len(FOOTPRINTS)))]
        n = int(rng.integers(1, (3 if B >= 120 else 2) + 1))
        pals = [FOOTPRINTS[int(rng.integers(len(FOOTPRINTS)))] for _ in range(n)]
        f = int(rng.integers(0, n + 1))                              # index of the free gap (0 = at the left upright)
        if MARGINS and B >= 144 and rng.random() < 0.5 and n >= 2:  # 144 in bays: often a free gap between loads
            f = int(rng.integers(1, n))
        req = (UPRIGHT_IN if f == 0 else FLUE_IN) + (UPRIGHT_IN if f == n else FLUE_IN)
        ftype = "upright-load" if f == 0 else "load-upright" if f == n else "load-load"
        bl, br = [0.0] * n, [0.0] * n                                # cargo overhang left / right of each pallet (in)
        if args.bulge:
            for k in range(n):
                if rng.random() < 0.25:
                    (bl if rng.random() < 0.5 else br)[k] = float(rng.uniform(1.0, 2.5))
            nb = [k for k in (f - 1, f) if 0 <= k < n]               # loads next to the designed free gap
            into = [k for k in nb if rng.random() < 0.75] or [nb[int(rng.integers(len(nb)))]]
            for k in into:
                (br if k == f - 1 else bl)[k] = float(rng.uniform(1.5, 3.0))
        th = [float(rng.uniform(*args.yaw) * rng.choice([-1, 1])) for _ in range(n)] if args.yaw else [0.0] * n
        cs = [abs(np.cos(np.radians(t))) for t in th]; sn = [abs(np.sin(np.radians(t))) for t in th]
        # extent along the beam of the (rotated) load = cargo rectangle (pallet w + overhangs) x d
        lw = [(p["w"] + bl[k] + br[k]) * cs[k] + p["d"] * sn[k] for k, p in enumerate(pals)]
        if TIGHT:
            m = margin_of(ftype)
            if MARGINS and ftype != "load-load" and rng.random() < 0.5:   # end gap: flue-side margin half the time
                m = MARGINS[0]
            G = q["w"] + req + (m if cat == "fits" else -m)
        else:
            G = q["w"] + req + (rng.uniform(2, 6) if cat == "fits" else rng.uniform(-4, -2) if cat == "code_trick"
                                else -req - rng.uniform(2, 8))
        others = [j for j in range(n + 1) if j != f]
        cmin = [UPRIGHT_IN if j in (0, n) else FLUE_IN for j in others]
        S = B - G - sum(lw) - sum(cmin)                              # extra space for the other gaps
        if not 0.5 * len(others) <= S <= 30 * len(others):
            continue
        ex = rng.dirichlet(np.ones(len(others))) * S
        if ex.min() < 0.5 or ex.max() > 30:
            continue
        L = [0.0] * (n + 1); L[f] = G
        for j, c, e in zip(others, cmin, ex):
            L[j] = c + e
        y, placed = 0.0, []
        for k in range(n):                                           # y0, y1 = load (cargo) extent; py = pallet
            y += L[k]
            pc = y + lw[k] / 2 - (br[k] - bl[k]) / 2 * np.cos(np.radians(th[k]))   # pallet centre (cargo is off-centre)
            ph = pals[k]["w"] / 2 * cs[k] + pals[k]["d"] / 2 * sn[k]  # pallet half extent along the beam
            placed.append(dict(pals[k], y0=y, y1=y + lw[k], py0=pc - ph, py1=pc + ph, pc=pc, yaw=th[k],
                               bulge=[bl[k], br[k]]))
            y += lw[k]
        assert abs(y + L[n] - B) < 1e-6
        gaps = level_gaps(placed, B)
        c, s_, _, j_ = classify(gaps, q["w"])
        if compliant(gaps) and c == cat and (not TIGHT or j_ == f):  # tight: the designed gap is the best one
            return dict(pallets=placed, design=dict(footprint=q, category=cat, free_gap_index=f,
                                                    margin=m if TIGHT else None))
    raise RuntimeError(f"could not plan a {cat} level for B = {B}")


def level_questions(rng, pl, B):
    """The designed question plus up to 2 other standard footprints that land cleanly in other categories."""
    gaps = level_gaps(pl["pallets"], B)
    d = pl["design"]; qs = [dict(footprint=d["footprint"], category=d["category"])]
    if TIGHT:                                                        # same gap, opposite answer: w -/+ 2 * margin
        m = d["margin"]
        w2 = d["footprint"]["w"] + (2 * m if d["category"] == "fits" else -2 * m)
        cat2 = "code_trick" if d["category"] == "fits" else "fits"
        cands = [fp for fp in FOOTPRINTS if abs(fp["w"] - w2) < 1e-9]
        if cands:
            fp = cands[int(rng.integers(len(cands)))]
            c, s_, _, j_ = classify(gaps, fp["w"])
            if c == cat2 and j_ == d["free_gap_index"]:
                qs.append(dict(footprint=fp, category=cat2))
        return qs
    by = {}
    for fp in FOOTPRINTS:
        c = classify(gaps, fp["w"])[0]
        if c and c != d["category"] and fp["w"] != d["footprint"]["w"]:
            by.setdefault(c, []).append(fp)
    for c in rng.permutation(sorted(by)):
        if len(qs) < 3:
            qs.append(dict(footprint=by[c][int(rng.integers(len(by[c])))], category=str(c)))
    return qs


def view_of(i, seed):
    """(view angle deg, + = robot on the +y side) of scene i; its own stream, so layouts do not depend on it."""
    if not args.oblique:
        return 0.0
    orng = np.random.default_rng([seed, i, 13])
    return float(orng.uniform(*args.oblique) * orng.choice([-1, 1]))


def plan_scene(i, seed):
    """-> rng, bays, aimed bay (camera target), asked levels [(bay, level)]."""
    rng = np.random.default_rng([seed, i])
    if args.beams:                                                   # one standard length for the whole scene
        widths = [int(args.beams[int(rng.integers(len(args.beams)))])] * N_BAYS
    else:
        widths = [BEAMS_IN[int(rng.integers(4))], BEAMS_IN[i % 4], BEAMS_IN[int(rng.integers(4))]]
    if args.ask == "far_top":                                        # end bay away from the robot + top levels
        aim = 0 if view_of(i, seed) > 0 else N_BAYS - 1
        asked = [(aim, 0), (aim, 1), (aim, 2), (TARGET_BAY, 2)]
        # balanced by shelf level: level lv of scene i is "fits" iff (i + lv) is even, so over any 2 consecutive
        # scenes every level gets one "yes" and one "no" design (the level must not predict the answer)
        cats = ["fits" if (i + lv) % 2 == 0 else "code_trick" for lv in range(3)]
        cats.append("code_trick" if cats[2] == "fits" else "fits")
    else:
        aim, asked = TARGET_BAY, [(TARGET_BAY, lv) for lv in range(3)]
        third = ["fits", "code_trick"][i % 2] if TIGHT else ["no_physical", "code_trick"][i % 2]
        cats = [str(c) for c in rng.permutation(["fits", "code_trick", third])]
    want = dict(zip(asked, cats))
    other_cats = ["fits", "code_trick"] if TIGHT else ["fits", "code_trick", "no_physical"]
    bays = []
    for b, B in enumerate(widths):
        levels = []
        for lv in range(3):
            cat = want[b, lv] if (b, lv) in want else str(rng.choice(other_cats))
            pl = plan_level(rng, B, cat)
            if (b, lv) in want:
                pl["questions"] = level_questions(rng, pl, B)
            levels.append(pl)
        bays.append(dict(bay=b, beam_in=B, levels=levels))
    return rng, bays, aim, asked


if args.plan_only:
    for i in range(args.start, args.n):
        _, bays, aim, asked = plan_scene(i, args.seed)
        print(f"scene_{i:03d}: bays {[b['beam_in'] for b in bays]} in, view {view_of(i, args.seed):+.1f} deg, "
              f"aimed bay {aim}, asked {asked}")
        for b_, lv in asked:
            B, pl = bays[b_]["beam_in"], bays[b_]["levels"][lv]
            gaps = level_gaps(pl["pallets"], B)
            print(f"  bay {b_} level {lv}: loads {[(p['name'], round(float(p['y0']), 2), round(float(p['y1']), 2), [round(x, 2) for x in p['bulge']]) for p in pl['pallets']]}")
            print(f"           gaps {[(round(float(g['len']), 2), g['req']) for g in gaps]}")
            for q in pl["questions"]:
                c, s, p, _ = classify(gaps, q["footprint"]["w"])
                print(f"           Q {q['footprint']['w']:.0f} x {q['footprint']['d']:.0f} in -> {q['category']} "
                      f"(slack {s:+.2f}, physical {p:+.2f})")
    sys.exit(0)

assert args.live is None or args.scene is not None, "--live needs --scene"
if args.scene is None:
    # one process per scene (the LiDAR stable-id map is built once per app); scene i uses seed (seed, i)
    import subprocess
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "generation.log", "a") as f:
        print(f"# {time.strftime('%Y-%m-%d %H:%M:%S')}  {' '.join(sys.argv)}", file=f)
    for i in range(args.start, args.n):
        r = subprocess.run([sys.executable, __file__, "--scene", str(i), "--seed", str(args.seed), "--out", args.out]
                           + (["--oblique", *map(str, args.oblique)] if args.oblique else [])
                           + (["--margin", str(args.margin)] if args.margin else [])
                           + (["--margins", *map(str, args.margins)] if args.margins else [])
                           + (["--bulge"] if args.bulge else []) + ["--ask", args.ask]
                           + ["--dist", *map(str, args.dist), "--sign_scale", str(args.sign_scale)]
                           + (["--yaw", *map(str, args.yaw)] if args.yaw else [])
                           + (["--sweep", "--sweep_step", str(args.sweep_step), "--sweep_margin", str(args.sweep_margin)]
                              if args.sweep else [])
                           + (["--sweep_dist", str(args.sweep_dist)] if args.sweep_dist else [])
                           + (["--views", *map(str, args.views)] if args.views else [])
                           + (["--beams", *map(str, args.beams)] if args.beams else [])
                           + (["--level_pitch", *map(str, args.level_pitch)] if args.level_pitch else [])
                           + ["--rack_style", args.rack_style] + (["--pallet_assets"] if args.pallet_assets else []),
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if not (out / f"scene_{i:03d}" / "scene.json").exists():
            sys.exit(f"scene {i} failed (exit {r.returncode}); rerun with --scene {i} to see the log")
    from PIL import Image, ImageDraw
    rows, md, ims = [], ["# Fire-code clearance questions\n"], []
    for d in sorted(out.glob("scene_*")):
        qs = json.loads((d / "questions.json").read_text())
        rows += qs
        md.append(f"## {d.name}\n\n![]({d.name}/preview.png)\n")
        md += [f"- **{q['id']}** ({q['category']}, slack {q['slack_in']:+.1f} in, physical {q['physical_in']:+.1f} in) "
               f"-> **{q['answer']}**  \n  {q['question']}\n" for q in qs]
        im = Image.open(d / "rgb.png").convert("RGB").resize((640, 480))
        ImageDraw.Draw(im).text((8, 8), d.name, fill=(255, 255, 0)); ims.append(im)
    if len(ims) > 16:                                                # big dataset: 6 columns of thumbnails
        ims = [im.resize((320, 240)) for im in ims]
    (out / "questions.jsonl").write_text("".join(json.dumps(q) + "\n" for q in rows))
    (out / "questions_review.md").write_text("\n".join(md))
    nc = 2 if len(ims) <= 16 else 6
    tw, th = ims[0].size if ims else (640, 480)
    grid = Image.new("RGB", (tw * nc, th * ((len(ims) + nc - 1) // nc)))
    for k, im in enumerate(ims):
        grid.paste(im, (tw * (k % nc), th * (k // nc)))
    grid.save(out / "overview.png")
    from collections import Counter
    print(f"{len(rows)} questions -> {out / 'questions.jsonl'}: {dict(Counter(q['category'] for q in rows))}, "
          f"answers {dict(Counter(q['answer'] for q in rows))}")
    sys.exit(0)

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": args.live is None})

from PIL import Image  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade  # noqa: E402
import isaacsim.core.experimental.utils.app as app_utils  # noqa: E402
import isaacsim.core.experimental.utils.stage as stage_utils  # noqa: E402
from isaacsim.sensors.experimental.rtx import (CameraSensor, Lidar, LidarSensor, RtxCamera,  # noqa: E402
                                               parse_generic_model_output_data, parse_object_ids,
                                               parse_stable_id_map_data)
from isaacsim.storage.native import get_assets_root_path  # noqa: E402

ROOT = get_assets_root_path()
ENV = "Isaac/Environments/Simple_Warehouse/warehouse.usd"
PROPS = f"{ROOT}/Isaac/Environments/Simple_Warehouse/Props/"
BOX_ASSETS = {"SM_CardBoxA_01.usd": (0.70, 0.50, 0.50), "SM_CardBoxB_01.usd": (0.50, 0.50, 0.50),
              "SM_CardBoxC_01.usd": (0.50, 0.50, 0.25)}            # native size (x, y, z), origin bottom centre
WALL_X = -10.13                                                      # inside face of the west wall
RACK_HALF = FRAME_DEPTH_IN * IN / 2
SHELF_NATIVE_D = 1.076                                               # SM_RackShelf_01 native depth
RACK_X = WALL_X + 0.25 + RACK_HALF                                   # rack centre line (world x)
FACE_X = RACK_X + RACK_HALF                                          # rack front plane
CAM_H, LIDAR_DZ, PITCH, HFOV = 1.0, 0.25, np.deg2rad(12), 90.0
W, H = 1280, 960
GOODS = {"pallet", "box"}
SIGN_W, SIGN_H = 0.36 * args.sign_scale, 0.15 * args.sign_scale     # 1x fits on the beam face (~0.16 m tall)
SIGN_DY = 0.24 * args.sign_scale                                     # first beam: level-1 sign left, floor sign right


def ref(path, url, t=(0, 0, 0), yaw_deg=0.0, scale=(1, 1, 1)):
    x = UsdGeom.Xform.Define(stage, path)
    x.AddTranslateOp().Set(Gf.Vec3d(*map(float, t)))
    x.AddRotateZOp().Set(float(yaw_deg))
    x.AddScaleOp().Set(Gf.Vec3f(*map(float, scale)))
    stage.DefinePrim(path + "/asset", "Xform").GetReferences().AddReference(url)
    return x.GetPrim()


def xform(path, t=(0, 0, 0), yaw_deg=0.0):
    x = UsdGeom.Xform.Define(stage, path)
    x.ClearXformOpOrder()
    x.AddTranslateOp().Set(Gf.Vec3d(*map(float, t)))
    x.AddRotateZOp().Set(float(yaw_deg))
    return x.GetPrim()


def T_world(path):
    return np.array(UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(
        Usd.TimeCode.Default())).T


def aabb(prim):
    r = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(prim).ComputeAlignedRange()
    return np.array(r.GetMin()), np.array(r.GetMax())


def obb(prim):
    b = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(prim)
    r = b.GetRange(); M = np.array(b.GetMatrix()).T
    A = M[:3, :3]; s = np.linalg.norm(A, axis=0)
    lo, hi = np.array(r.GetMin()), np.array(r.GetMax())
    return A @ ((lo + hi) / 2) + M[:3, 3], (hi - lo) * s, A / s


def look_at_wxyz(pos, target):
    from scipy.spatial.transform import Rotation
    f = (target - pos) / np.linalg.norm(target - pos)
    r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r)
    u = np.cross(r, f)
    x, y, z, w = Rotation.from_matrix(np.stack([r, u, -f], 1)).as_quat()
    return [w, x, y, z], np.stack([r, -u, f], 1)


def project(P, T_wc, K):
    Pc = (np.atleast_2d(P) - T_wc[:3, 3]) @ T_wc[:3, :3]
    uv = Pc @ K.T
    return uv[:, :2] / uv[:, 2:3], Pc[:, 2]


def beam_profile(prim, y0, y1):
    """(top, bottom) z of a shelf over the middle 80 % of its span (end connectors and lips excluded)."""
    m = 0.1 * (y1 - y0); z = []
    for p in Usd.PrimRange(prim):
        if p.IsA(UsdGeom.Mesh):
            v = np.array(UsdGeom.Mesh(p).GetPointsAttr().Get())
            M = T_world(str(p.GetPath())); wv = v @ M[:3, :3].T + M[:3, 3]
            z.append(wv[(wv[:, 1] > y0 + m) & (wv[:, 1] < y1 - m), 2])
    z = np.concatenate(z)
    return float(z.max()), float(z.min())


def sign_texture(text, up, tex_dir):
    p = tex_dir / f"{text}_{'up' if up else 'down'}.png"
    if not p.exists():
        from PIL import ImageDraw, ImageFont
        import matplotlib.font_manager as fm
        font = ImageFont.truetype(fm.findfont(fm.FontProperties(family="DejaVu Sans", weight="bold")), 290)
        im = Image.new("RGB", (880, 360), "white"); d = ImageDraw.Draw(im)
        d.rectangle([7, 7, 872, 352], outline="black", width=16)
        cx, cy, r = 175, 180, 100
        tri = [(cx - r, cy + 75), (cx + r, cy + 75), (cx, cy - 95)] if up else [(cx - r, cy - 75), (cx + r, cy - 75), (cx, cy + 95)]
        d.polygon(tri, fill="black")
        d.text((585, 190), text, font=font, fill="black", anchor="mm")
        im.save(p)
    return p.resolve().as_uri()                                      # file:// (a bare path fails on a hosted stage)


def add_sign(path, center, tex):
    u, v = np.array([0, 1.0, 0]), np.array([0, 0, 1.0])              # +x face: right = +y as seen from the aisle
    P = [center + a * u * SIGN_W / 2 + b * v * SIGN_H / 2 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*map(float, q)) for q in P])
    mesh.CreateFaceVertexCountsAttr([4]); mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateNormalsAttr([Gf.Vec3f(1, 0, 0)] * 4); mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateDoubleSidedAttr(True)
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(
        [Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)])
    mat = UsdShade.Material.Define(stage, path + "_mat")
    pbr = UsdShade.Shader.Define(stage, path + "_mat/pbr"); pbr.CreateIdAttr("UsdPreviewSurface")
    pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.7)
    rd = UsdShade.Shader.Define(stage, path + "_mat/st"); rd.CreateIdAttr("UsdPrimvarReader_float2")
    rd.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tx = UsdShade.Shader.Define(stage, path + "_mat/tex"); tx.CreateIdAttr("UsdUVTexture")
    tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(tex)
    tx.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), "result")
    tx.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(pbr.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    return np.array(P)


def pbr_mat(path, color, rough=0.5, metal=0.3):
    m = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/pbr"); sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, color)))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(rough))
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metal))
    m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return m


def bind_strong(prim, m):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(m, UsdShade.Tokens.strongerThanDescendants)


def mesh_boxes(path, boxes, m):
    """One Mesh from many boxes (centre, size[, R: local box axes as columns])."""
    P, idx, cnt = [], [], []
    corners = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)])
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    for b in boxes:
        c, sz = np.asarray(b[0], float), np.asarray(b[1], float)
        R = np.asarray(b[2], float) if len(b) > 2 else np.eye(3)
        base = len(P)
        P += list(((corners * sz) @ R.T) + c)
        for f in faces:
            idx += [base + k for k in f]; cnt.append(4)
    me = UsdGeom.Mesh.Define(stage, path)
    me.CreatePointsAttr([Gf.Vec3f(*map(float, q)) for q in P])
    me.CreateFaceVertexCountsAttr(cnt); me.CreateFaceVertexIndicesAttr(idx)
    me.CreateSubdivisionSchemeAttr("none")
    bind_strong(me.GetPrim(), m)
    return me.GetPrim()


def grab_scan(sensor, idmap_cache, skip=2, distinct=False):
    """One complete LiDAR scan (points in the LiDAR frame, prim paths), after skipping `skip` complete scans.
    distinct: count only scans that differ from the previous one (the annotator keeps returning the last scan until a
    new one completes, so after moving the sensor this skips the stale scan and the one that straddles the move)."""
    seen, last = 0, None
    for _ in range(2000):
        app.update()
        raw, _ = sensor.get_data("generic-model-output")
        if raw is None:
            continue
        g = parse_generic_model_output_data(raw)
        if g.numElements == 0 or not g.scanComplete:
            continue
        if distinct:
            sig = (g.numElements, np.asarray(g.z)[:64].tobytes())
            if sig == last:
                continue
            last = sig
        seen += 1
        if seen <= skip:
            continue
        az, el, r = (np.radians(np.asarray(g.x)), np.radians(np.asarray(g.y)), np.asarray(g.z))
        pts = np.stack([r * np.cos(el) * np.cos(az), r * np.cos(el) * np.sin(az), r * np.sin(el)], 1)
        sm, _ = sensor.get_data("stable-id-map")
        if sm is not None:
            idmap_cache.update(parse_stable_id_map_data(sm.numpy() if hasattr(sm, "numpy") else sm))
        ids = parse_object_ids(np.asarray(g.objId))
        if not set(ids) <= idmap_cache.keys():
            continue
        ok = r >= 0.5                                                # invalid zero-range returns (OS0 min range 0.5 m)
        return pts[ok].astype(np.float32), [idmap_cache[u] for u, k in zip(ids, ok) if k]
    raise RuntimeError("no complete LiDAR scan with all object ids resolved")


def label_of(path, objs_by_path):
    p = path
    while p and p != "/":
        if p in objs_by_path:
            return objs_by_path[p]
        p = p.rsplit("/", 1)[0]
    if path.startswith(("/World/Robot", "/World/lidar", "/World/cam")):
        return "robot"
    parts = path.split("/")
    return "env/" + re.sub(r"_?\d+$", "", parts[2] if len(parts) > 2 and parts[1] == "Root" else parts[1])


def preview(out, rgb, overview, scene, views=None):
    """views: [(title, rgb, signs)] to show every view of a multi-view scene in the top row instead of `rgb`."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tops = views or [("robot camera (yellow: signs of the asked bays that are readable)", rgb, None)]
    fig = plt.figure(figsize=(16 if len(tops) == 1 else 8 * (len(tops) + 1) / 2, 13))
    for k, (title, im, sg_) in enumerate(tops):
        ax = fig.add_subplot(2, len(tops) + 1, k + 1); ax.imshow(im); ax.axis("off"); ax.set_title(title, fontsize=10)
        for _, lv in scene:
            s_ = lv["sign"] if sg_ is None else sg_[lv["sign"]["name"]]
            if s_["readable"]:
                ax.text(*s_["center_px"], lv["number"], fontsize=8, ha="center", va="center",
                        bbox=dict(fc="yellow", ec="none", alpha=0.6, pad=1))
    ax = fig.add_subplot(2, len(tops) + 1, len(tops) + 1); ax.imshow(overview); ax.axis("off")
    ax.set_title("overview", fontsize=10)
    ax = fig.add_subplot(2, 1, 2)
    Bmax = max(bg["beam_in"] for bg, _ in scene)
    for row, (bg, lv) in enumerate(scene):
        B, z0 = bg["beam_in"], row * 1.0
        ax.add_patch(plt.Rectangle((-5, z0), 5, 0.8, color="0.4")); ax.add_patch(plt.Rectangle((B, z0), 5, 0.8, color="0.4"))
        for ld in lv["loads"]:
            y0, y1 = ld["y_in"]
            ax.add_patch(plt.Rectangle((y0, z0 + 0.05), y1 - y0, 0.55, color="#c9a46c"))
            py0, py1 = ld.get("pallet_y_in", ld["y_in"])
            ax.add_patch(plt.Rectangle((py0, z0 + 0.05), py1 - py0, 0.1, color="#6b5a3e"))   # pallet under the cargo
            ax.text((y0 + y1) / 2, z0 + 0.32, f"{ld['footprint']}\n{y1 - y0:.0f} in", ha="center", va="center", fontsize=8)
        for g in lv["gaps"]:
            ax.annotate("", (g["y_in"][0], z0 + 0.7), (g["y_in"][1], z0 + 0.7), arrowprops=dict(arrowstyle="<->", lw=0.8))
            ax.text(sum(g["y_in"]) / 2, z0 + 0.75, f"{g['len_in']:.1f} (needs w+{g['req_in']:.0f})", ha="center", fontsize=8)
        qs = "\n".join(f"{q['load_in'][0]:.0f}x{q['load_in'][1]:.0f}x{q['load_in'][2]:.0f}: {q['answer']} ({q['category']}, "
                       f"slack {q['slack_in']:+.1f})" for q in lv["questions"])
        ax.text(Bmax + 8, z0 + 0.4, f"bay {lv['number']} ({B} in): {LEVEL_NAMES[lv['level']]}, clear h "
                f"{lv['clear_height_in']:.1f} in\n{qs}", va="center", fontsize=8)
    ax.set_xlim(-8, Bmax + 75); ax.set_ylim(-0.1, len(scene) * 1.0); ax.set_yticks([])
    ax.set_xlabel("inches from the left upright face (as seen by the robot)")
    ax.set_title(f"asked levels ({FRAME_DEPTH_IN} in deep; tan = cargo, dark = pallet); questions (w along beam x d deep x h)",
                 fontsize=10)
    fig.tight_layout(); fig.savefig(out / "preview.png", dpi=80); plt.close(fig)


# ---------------------------------------------------------------- environment
ok, stage = stage_utils.open_stage(f"{ROOT}/{ENV}")
assert ok
while stage_utils.is_stage_loading():
    app.update()
HIDE = ("SM_RackFrame", "SM_RackShelf", "SM_PaletteA", "SM_CardBox", "KLT_Bins", "SM_Rackshield", "SM_SignCVer",
        "S_AisleSign", "SM_FireExtinguisher", "SM_PushcartA", "Camera")
for p in stage.GetPrimAtPath("/Root").GetChildren():
    if p.GetName().startswith(HIDE):
        p.SetActive(False)

i = args.scene
rng, plan, AIM, ASKED = plan_scene(i, args.seed)
out_root = Path(args.out); out_root.mkdir(parents=True, exist_ok=True)
log = open(out_root / "generation.log", "a")
t0 = time.time()
arng = np.random.default_rng([args.seed, i, 29])                    # appearance stream
UPRIGHT_COLORS = {"blue": (0.08, 0.22, 0.55), "green": (0.08, 0.38, 0.2), "grey": (0.45, 0.47, 0.5),
                  "yellow": (0.85, 0.66, 0.08), "orange": (0.85, 0.35, 0.05)}
BEAM_COLORS = {"orange": (0.9, 0.38, 0.05), "yellow": (0.9, 0.72, 0.1), "blue": (0.1, 0.25, 0.6),
               "red": (0.65, 0.08, 0.06), "grey": (0.5, 0.52, 0.55)}
PAL_ASSETS = {"SM_PaletteA_01": (1.2132, 1.0029, 0.2111), "SM_PaletteA_02": (1.2166, 0.8055, 0.2086)}  # native size
STYLE = dict(kind="asset")
if args.rack_style == "random":
    STYLE = dict(kind=str(arng.choice(["asset", "asset_recolor", "box"], p=[0.25, 0.35, 0.4])))
    if STYLE["kind"] != "asset":
        STYLE.update(upright_color=str(arng.choice(list(UPRIGHT_COLORS))), beam_color=str(arng.choice(list(BEAM_COLORS))))
    if STYLE["kind"] == "box":                                       # roll-formed box beams on square tube posts
        STYLE.update(post_in=float(arng.choice([3.0, 3.0, 4.0])), beam_h_in=float(arng.choice([4.0, 4.5, 5.0, 6.0])),
                     beam_d_in=1.75, beam_recess_in=round(float(arng.uniform(0.0, 0.75)), 2),
                     deck=str(arng.choice(["wire", "none"])))
if args.level_pitch:
    STYLE["level_pitch_in"] = int(arng.choice(np.arange(args.level_pitch[0], args.level_pitch[1] + 1, 2)))
    SHELF_Z = [k * STYLE["level_pitch_in"] * IN for k in (1, 2, 3)]

# ---- rack: uprights at bay boundaries (centre spacing = beam length + upright width), shelves scaled to the bay
objs = {}


def add_obj(name, prim, asset, category):
    objs[name] = dict(name=name, prim=prim, path=str(prim.GetPath()), asset=asset, category=category)


if STYLE["kind"] == "box":
    UPRIGHT_HALF = STYLE["post_in"] * IN / 2
else:
    probe = ref("/World/Probe", PROPS + "SM_RackFrame_03.usd", (0, -50, 0), 90.0)
    plo, phi = aabb(probe); UPRIGHT_HALF = float((phi[1] - plo[1]) / 2); probe.SetActive(False)
    UPRIGHT_SY = 2 * RACK_HALF / float(phi[0] - plo[0])              # frame depth (local y -> world x) to 42 in
pitch = [b["beam_in"] * IN + 2 * UPRIGHT_HALF for b in plan]
y_c = float(rng.uniform(-3.0, 3.0))
ys = [y_c - sum(pitch) / 2]
for p_ in pitch:
    ys.append(ys[-1] + p_)
beams = {}
BEAM_FRONT_X = FACE_X                                                # front face of the front beams (sign mount)


def recolor(prim, sections):
    """Bind a colour to the named mesh sections (e.g. Section1) under a referenced rack asset."""
    for q in Usd.PrimRange(prim):
        if q.IsA(UsdGeom.Mesh) and q.GetName() in sections:
            bind_strong(q, sections[q.GetName()])


if STYLE["kind"] == "box":
    # frame: front + rear square posts (front face on the rack face), horizontal + diagonal lacing between them;
    # per bay and level a front and a rear box beam whose tops carry the loads, wire decking or none
    m_up = pbr_mat("/World/Looks/rack_upright", UPRIGHT_COLORS[STYLE["upright_color"]], 0.45, 0.4)
    m_bm = pbr_mat("/World/Looks/rack_beam", BEAM_COLORS[STYLE["beam_color"]], 0.45, 0.4)
    m_dk = pbr_mat("/World/Looks/rack_deck", (0.55, 0.57, 0.6), 0.4, 0.85)
    pw, hb, bd, rec = (STYLE[k] * IN for k in ("post_in", "beam_h_in", "beam_d_in", "beam_recess_in"))
    x_f, x_r = FACE_X, FACE_X - 2 * RACK_HALF
    BEAM_FRONT_X = x_f - rec
    top = SHELF_Z[-1] + 0.3
    for k, yu in enumerate(ys):
        name = f"upright_{k}_0"
        g = xform(f"/World/Rack/{name}")
        bx = [([x_f - pw / 2, yu, top / 2], [pw, pw, top]), ([x_r + pw / 2, yu, top / 2], [pw, pw, top])]
        span, zz = 2 * RACK_HALF - 2 * pw, np.arange(0.15, top - 0.1, 1.1)
        for a_, b_ in zip(zz, zz[1:]):
            bx.append(([(x_f + x_r) / 2, yu, a_], [span, 0.03, 0.03]))
            ang = np.arctan2(b_ - a_, span) * (1 if int(a_ / 1.1) % 2 else -1)
            c_, s_ = np.cos(ang), np.sin(ang)
            bx.append(([(x_f + x_r) / 2, yu, (a_ + b_) / 2], [np.hypot(span, b_ - a_), 0.025, 0.025],
                       [[c_, 0, -s_], [0, 1, 0], [s_, 0, c_]]))
        mesh_boxes(f"/World/Rack/{name}/frame", bx, m_up)
        add_obj(name, g, "box_frame", "rack_upright")
    for b, bay in enumerate(plan):
        y0, y1 = ys[b] + UPRIGHT_HALF, ys[b + 1] - UPRIGHT_HALF
        for lv, z in enumerate(SHELF_Z):
            name = f"shelf_b{b}_{lv}"
            g = xform(f"/World/Rack/{name}")
            bx = [([x_f - rec - bd / 2, (y0 + y1) / 2, z - hb / 2], [bd, y1 - y0, hb]),
                  ([x_r + rec + bd / 2, (y0 + y1) / 2, z - hb / 2], [bd, y1 - y0, hb])]
            mesh_boxes(f"/World/Rack/{name}/beams", bx, m_bm)
            if STYLE["deck"] == "wire":                              # channels front-to-back + wire mesh, flush on top
                xa, xb = x_r + rec + bd, x_f - rec - bd
                wires = [([(xa + xb) / 2, y0 + (y1 - y0) * q, z - 0.02], [xb - xa, 0.03, 0.04]) for q in (0.2, 0.5, 0.8)]
                wires += [([(xa + xb) / 2, yy, z - 0.003], [xb - xa, 0.004, 0.004]) for yy in np.arange(y0 + 0.03, y1, 0.064)]
                wires += [([xx, (y0 + y1) / 2, z - 0.008], [0.004, y1 - y0, 0.004]) for xx in np.arange(xa + 0.03, xb, 0.1)]
                mesh_boxes(f"/World/Rack/{name}/deck", wires, m_dk)
            add_obj(name, g, "box_beam", "rack_beam")
            beams[b, lv] = (float(z), float(z - hb))                 # (top, bottom) z
else:
    rec_up = rec_bm = None
    if STYLE["kind"] == "asset_recolor":                             # posts + lacing / beams; the decking keeps its own
        m_up = pbr_mat("/World/Looks/rack_upright", UPRIGHT_COLORS[STYLE["upright_color"]], 0.45, 0.4)
        m_bm = pbr_mat("/World/Looks/rack_beam", BEAM_COLORS[STYLE["beam_color"]], 0.45, 0.4)
        rec_up, rec_bm = {"Section0": m_up, "Section1": m_up}, {"Section2": m_bm}
    for k, yu in enumerate(ys):
        for z in (0.0, 3.0):
            name = f"upright_{k}_{int(z)}"
            add_obj(name, ref(f"/World/Rack/{name}", PROPS + "SM_RackFrame_03.usd", (RACK_X, yu, z), 90.0,
                              (1, UPRIGHT_SY, 1)), "SM_RackFrame_03", "rack_upright")
            if rec_up:
                recolor(objs[name]["prim"], rec_up)
    for b, bay in enumerate(plan):
        yc = (ys[b] + ys[b + 1]) / 2
        for lv, z in enumerate(SHELF_Z):
            name = f"shelf_b{b}_{lv}"
            add_obj(name, ref(f"/World/Rack/{name}", PROPS + "SM_RackShelf_01.usd", (RACK_X, yc, z), 90.0,
                              (pitch[b] / 4.0, 2 * RACK_HALF / SHELF_NATIVE_D, 1)), "SM_RackShelf_01", "rack_beam")
            if rec_bm:
                recolor(objs[name]["prim"], rec_bm)
            beams[b, lv] = beam_profile(objs[name]["prim"], ys[b], ys[b + 1])   # (top, bottom) z

# ---- loads: pallets (scaled SM_PaletteA_01) centred in depth, boxes flush with the pallet edges
box_url = {k: PROPS + k for k in BOX_ASSETS}


def add_box_grid(prefix, y0, y1, x0, x1, zb, hmax, rng, rot=None):
    """Boxes filling [y0, y1] x [x0, x1] edge to edge (so their union is exactly that footprint), random layers;
    rot = (cx, cy, deg): then the whole stack is rotated by deg about (cx, cy)."""
    asset = str(rng.choice(list(BOX_ASSETS))); nat = BOX_ASSETS[asset]
    ny = max(1, int(np.ceil((y1 - y0) / 0.62))); nx = max(1, int(np.ceil((x1 - x0) / 0.62)))
    h = float(rng.uniform(0.22, 0.42))
    nz = max(1, min(int(rng.integers(1, max(2, int(hmax // h)) + 1)), int(hmax // h)))
    by, bx = (y1 - y0) / ny, (x1 - x0) / nx
    for iz in range(nz):
        for iy in range(ny):
            for ix in range(nx):
                name = f"{prefix}_box_{iy}_{ix}_{iz}"
                t = (x0 + (ix + 0.5) * bx, y0 + (iy + 0.5) * by, zb + iz * h)
                yaw = 90.0
                if rot:
                    cx, cy, deg = rot; a = np.radians(deg); dx, dy = t[0] - cx, t[1] - cy
                    t = (cx + np.cos(a) * dx - np.sin(a) * dy, cy + np.sin(a) * dx + np.cos(a) * dy, t[2]); yaw += deg
                add_obj(name, ref(f"/World/Goods/{name}", box_url[asset], t, yaw,
                                  (by / nat[0], bx / nat[1], h / nat[2])), asset.replace(".usd", ""), "box")


def level_z(b, lv):
    """(support z, underside of the beam above) for level lv of bay b."""
    return (0.0 if lv == 0 else beams[b, lv - 1][0]), beams[b, lv][1]


for b, bay in enumerate(plan):
    ya = ys[b] + UPRIGHT_HALF                                        # left upright face (as seen from the aisle: -y)
    for lv, pl in enumerate(bay["levels"]):
        zs, ztop = level_z(b, lv)
        for j, p in enumerate(pl["pallets"]):
            w, d = p["w"] * IN, p["d"] * IN
            yc = ya + (p["py0"] + p["py1"]) / 2 * IN                # pallet centre
            pa = str(arng.choice(list(PAL_ASSETS))) if args.pallet_assets else "SM_PaletteA_01"
            nat = PAL_ASSETS[pa]
            yaw, s = (90.0, (w / nat[0], d / nat[1])) if w >= d else (0.0, (d / nat[0], w / nat[1]))
            yaw += p.get("yaw", 0.0)
            prefix = f"b{b}_l{lv}_p{j}"
            add_obj(f"{prefix}_pallet", ref(f"/World/Goods/{prefix}_pallet", PROPS + pa + ".usd", (RACK_X, yc, zs),
                                            yaw, (*s, DECK_IN * IN / nat[2])), pa, "pallet")
            objs[f"{prefix}_pallet"].update(footprint=p["name"], load=prefix)
            if rng.random() < 0.8 or args.bulge:                     # cargo spans the load extent (pallet + overhang)
                pc, (bl_, br_) = ya + p.get("pc", (p["py0"] + p["py1"]) / 2) * IN, p["bulge"]
                add_box_grid(prefix, pc - w / 2 - bl_ * IN, pc + w / 2 + br_ * IN, RACK_X - d / 2, RACK_X + d / 2,
                             zs + DECK_IN * IN, ztop - zs - DECK_IN * IN - 4 * IN, rng,
                             rot=(RACK_X, pc, p.get("yaw", 0.0)) if p.get("yaw") else None)

for o in objs.values():
    o["aabb"] = aabb(o["prim"])

# ---- bay signs: every opening (bay x level) gets a distinct 2-digit number on a beam face. Second-beam level:
# "^ NN" centred on the second beam; first beam: "^ NN" (its own level, left) and "v NN" (floor level, right).
nums = np.random.default_rng([args.seed, i, 7]).choice(np.arange(10, 100), N_BAYS * 3, replace=False)
tex_dir = out_root / "_sign_textures"; tex_dir.mkdir(exist_ok=True)
signs = {}
for b in range(N_BAYS):
    for lv in range(3):
        num = f"{nums[b * 3 + lv]:02d}"
        top, bot = beams[b, max(lv - 1, 0)]
        dy = {0: SIGN_DY, 1: -SIGN_DY, 2: 0.0}[lv]
        name = f"sign_{num}"
        zc_ = top - SIGN_H / 2 if args.rack_style != "asset" else (top + bot) / 2   # new styles: hang from the top
        x_s = (BEAM_FRONT_X if args.rack_style != "asset" else FACE_X) + 0.006
        P = add_sign(f"/World/Signs/{name}", np.array([x_s, (ys[b] + ys[b + 1]) / 2 + dy, zc_]),
                     sign_texture(num, lv > 0, tex_dir))
        objs[name] = dict(name=name, prim=stage.GetPrimAtPath(f"/World/Signs/{name}"), path=f"/World/Signs/{name}",
                          asset="bay_sign", category="bay_sign", aabb=(P.min(0), P.max(0)))
        signs[b, lv] = dict(number=num, name=name, arrow="up" if lv > 0 else "down", corners_world=P.round(4).tolist())

# ---- measured level geometry, compliance of every load, questions (target bay) checked against the plan
PREAMBLE = ("The image is from a mobile robot's camera facing a warehouse pallet rack. Every bay (one shelf opening "
            "between two uprights, from the surface its loads rest on up to the beam above) is labelled with a "
            "numbered sign on a beam: ▲ NN marks the bay above the sign, ▼ NN the bay below it. Bay {n} is "
            "{B:.0f} in wide between the inside faces of its uprights, {D:.0f} in deep, and has {hc:.1f} in of clear "
            "height up to the beam above. The loads already in bay {n} stay where they are. ")
Q = ("Can one more pallet load measuring {w:.0f} in wide (along the beam) x {d:.0f} in deep (into the rack) x {h:.0f} "
     "in tall be placed in bay {n} without violating NFPA 13? NFPA 13 requires at least 6 in of transverse flue "
     "space between adjacent loads, and at least 3 in between a load and an upright. Answer yes, no, or cannot tell.")
bays_geo, questions = [], []
for b, bay in enumerate(plan):
    ya, yb = ys[b] + UPRIGHT_HALF, ys[b + 1] - UPRIGHT_HALF
    B = bay["beam_in"]
    assert abs((yb - ya) / IN - B) < 0.01, (yb - ya) / IN
    levels = []
    for lv, pl in enumerate(bay["levels"]):
        zs, ztop = level_z(b, lv)
        inside = [o for o in objs.values() if o["category"] in GOODS and zs - 0.05 <= o["aabb"][0][2] < ztop
                  and o["aabb"][1][1] > ya and o["aabb"][0][1] < yb]
        iv = sorted([(o["aabb"][0][1] - ya) / IN, (o["aabb"][1][1] - ya) / IN] for o in inside)
        merged = []
        for a_, b_ in iv:
            if merged and a_ <= merged[-1][1] + 0.01:
                merged[-1][1] = max(merged[-1][1], b_)
            else:
                merged.append([a_, b_])
        assert len(merged) == len(pl["pallets"]), (b, lv, merged)
        for (a_, b_), p in zip(merged, sorted(pl["pallets"], key=lambda p: p["y0"])):
            assert abs(a_ - p["y0"]) < 0.15 and abs(b_ - p["y1"]) < 0.15, (b, lv, merged, p)   # mesh bounds: ~1.5 mm
        meas = [dict(y0=a_, y1=b_) for a_, b_ in merged]
        gaps = level_gaps(meas, B)
        assert compliant(gaps), (b, lv, gaps)
        names = sorted(pl["pallets"], key=lambda p: p["y0"])
        num = signs[b, lv]["number"]
        lvl = dict(level=lv, name=LEVEL_NAMES[lv], number=num, sign=signs[b, lv],
                   support_z=round(zs, 4), beam_above_bottom_z=round(ztop, 4),
                   clear_height_in=round((ztop - zs) / IN, 2),
                   loads=[dict(footprint=p["name"], w_in=p["w"], d_in=p["d"], y_in=[round(a_, 2), round(b_, 2)],
                               pallet_y_in=[round(p["py0"], 2), round(p["py1"], 2)],
                               cargo_overhang_in=[round(x, 2) for x in p["bulge"]], yaw_deg=round(p.get("yaw", 0.0), 2))
                          for p, (a_, b_) in zip(names, merged)],
                   gaps=[dict(y_in=[round(g["y0"], 2), round(g["y1"], 2)], len_in=round(g["len"], 2), req_in=g["req"],
                              between=g["between"]) for g in gaps],
                   design=dict(category=pl["design"]["category"], free_gap_index=pl["design"]["free_gap_index"]),
                   questions=[])
        if (b, lv) in ASKED:
            hc = (ztop - zs) / IN
            for k, q in enumerate(pl["questions"]):
                fp = q["footprint"]
                c, s, p_, j = classify(gaps, fp["w"])
                assert c == q["category"], (lv, q, c, s, p_)
                assert not TIGHT or abs(abs(s) - pl["design"]["margin"]) < 0.15, (lv, q, s)  # mesh ~0.06 in
                # how far the loads next to the best gap reach past their pallets into it (cargo overhang, and
                # with --yaw the rotated cargo vs the rotated pallet), along the beam
                lft = names[j - 1]["y1"] - names[j - 1]["py1"] if j > 0 else 0.0
                rgt = names[j]["py0"] - names[j]["y0"] if j < len(names) else 0.0
                h = int(rng.integers(30, int(hc - 6) + 1))
                qq = dict(id=f"scene_{i:03d}_bay{num}_q{k}", scene=f"scene_{i:03d}", image=f"scene_{i:03d}/rgb.png",
                          bay_number=num, level=lv, level_name=LEVEL_NAMES[lv], bay_width_in=B, bay_depth_in=FRAME_DEPTH_IN,
                          clear_height_in=round(hc, 1), load_in=[fp["w"], fp["d"], float(h)], footprint=fp["name"],
                          question=PREAMBLE.format(n=num, B=B, D=FRAME_DEPTH_IN, hc=hc) +
                          Q.format(w=fp["w"], d=fp["d"], h=h, n=num),
                          answer=ANSWER[c], category=c, designed=k == 0, slack_in=round(s, 2), physical_in=round(p_, 2),
                          best_gap=dict(y_in=[round(gaps[j]["y0"], 2), round(gaps[j]["y1"], 2)],
                                        len_in=round(gaps[j]["len"], 2), req_in=gaps[j]["req"], between=gaps[j]["between"],
                                        cargo_overhang_into_gap_in=round(lft + rgt, 2)),
                          bay_index=b, aimed_bay=b == AIM, margin_in=pl["design"]["margin"])
                lvl["questions"].append(qq)
        levels.append(lvl)
    bays_geo.append(dict(bay=b, beam_in=B, y_range=[round(ys[b], 4), round(ys[b + 1], 4)],
                         clear_y_range=[round(ya, 4), round(yb, 4)], levels=levels))

# ---- robot, camera, LiDAR
robot = xform("/World/Robot")
ref("/World/Robot/carter", f"{ROOT}/Isaac/Robots/NVIDIA/NovaCarter/nova_carter.usd")
mast = UsdGeom.Cylinder.Define(stage, "/World/Robot/mast")
mast.CreateRadiusAttr(0.025); mast.CreateHeightAttr(0.75)
UsdGeom.Xformable(mast).AddTranslateOp().Set(Gf.Vec3d(-0.05, 0, 0.55 + 0.375))
cam = RtxCamera("/World/cam", tick_rate=0.0)
cam.camera.set_focal_lengths(18.0)
cam.camera.set_apertures(horizontal_apertures=36.0, vertical_apertures=36.0 * H / W)
cam.camera.set_clipping_ranges(0.05, 100.0)
cam_sensor = CameraSensor(cam, resolution=(H, W), annotators=["rgb", "distance_to_image_plane", "instance_id_segmentation"])
fx = 18.0 / 36.0 * W
K = np.array([[fx, 0, W / 2], [0, fx, H / 2], [0, 0, 1.0]])
lidar = Lidar.create(path="/World/lidar", config="OS0", variant="OS0_REV7_128ch10hz1024res",
                     aux_output_level="FULL", accumulate_outputs=True)
lidar_sensor = LidarSensor(lidar, annotators=["generic-model-output", "stable-id-map"])
LIDAR_PRIM = next(str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath("/World/lidar"))
                  if p.GetTypeName() == "OmniLidar")



def place_robot(view_deg, dist, lat):
    """Robot facing the aimed bay's centre from view_deg off its face normal, camera dist from the face (+ lat along
    it); sets the robot, camera and LiDAR poses."""
    va = np.radians(view_deg)
    fwd = -np.array([np.cos(va), np.sin(va), 0.0])                   # camera looks at the bay centre (face plane)
    robot_yaw = 180.0 + view_deg
    robot_xy = np.array([FACE_X, (ys[AIM] + ys[AIM + 1]) / 2 + lat]) - (dist + 0.05) * fwd[:2]   # camera 0.05 m ahead
    robot.GetAttribute("xformOp:translate").Set(Gf.Vec3d(float(robot_xy[0]), float(robot_xy[1]), 0.0))
    robot.GetAttribute("xformOp:rotateZ").Set(robot_yaw)
    cam_pos = np.array([*robot_xy, 0.0]) + 0.05 * fwd + [0, 0, CAM_H]
    lidar_pos = cam_pos + [0, 0, LIDAR_DZ]
    q_cam, R_cv = look_at_wxyz(cam_pos, cam_pos + fwd * np.cos(PITCH) + [0, 0, np.sin(PITCH)])
    cam.set_world_poses(positions=[cam_pos.tolist()], orientations=[q_cam])
    lidar.set_world_poses(positions=[lidar_pos.tolist()],
                          orientations=[[float(np.cos(np.radians(robot_yaw) / 2)), 0, 0, float(np.sin(np.radians(robot_yaw) / 2))]])
    return fwd, robot_yaw, robot_xy, cam_pos, lidar_pos, R_cv


if args.views:                                                       # one --dist draw per view, aimed at the centre
    VIEWS = [dict(view_deg=float(a), dist=float(rng.uniform(*args.dist)), lat=0.0) for a in args.views]
else:
    dist, lat = float(rng.uniform(*args.dist)), float(rng.uniform(-0.3, 0.3))
    VIEWS = [dict(view_deg=view_of(i, args.seed), dist=dist, lat=0.0 if args.oblique else lat)]   # own stream
REF = int(np.argmin([abs(v["view_deg"]) for v in VIEWS]))           # reference view: closest to square

if args.live is not None:                                            # teleop moves the robot kinematically: keep
    from pxr import UsdPhysics                                       # physics off its links
    for p_ in Usd.PrimRange(stage.GetPrimAtPath("/World/Robot")):
        if p_.HasAPI(UsdPhysics.ArticulationRootAPI):
            p_.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        if p_.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(p_).CreateRigidBodyEnabledAttr(False)
idmap = {}
for k_v, v in enumerate(VIEWS):
    fwd, robot_yaw, robot_xy, cam_pos, lidar_pos, R_cv = place_robot(v["view_deg"], v["dist"], v["lat"])
    if k_v == 0:
        app_utils.play(commit=True)
    for _ in range(40):
        app.update()
    rgb, _ = cam_sensor.get_data("rgb"); depth, _ = cam_sensor.get_data("distance_to_image_plane")
    seg, seg_info = cam_sensor.get_data("instance_id_segmentation")
    v.update(rgb=rgb.numpy()[..., :3].copy(), depth=depth.numpy().squeeze().astype(np.float32),
             seg=seg.numpy().squeeze().copy(), seg_info=dict(seg_info or {}))
    v["pts"], v["paths"] = grab_scan(lidar_sensor, idmap, skip=2, distinct=k_v > 0)
    T_wc_ = np.eye(4); T_wc_[:3, :3] = R_cv; T_wc_[:3, 3] = cam_pos
    v.update(fwd=fwd, robot_yaw=robot_yaw, robot_xy=robot_xy, cam_pos=cam_pos, lidar_pos=lidar_pos, R_cv=R_cv,
             T_wl=T_world(LIDAR_PRIM), T_wc=T_wc_, T_wb=T_world("/World/Robot"))
V = VIEWS[REF]                                                       # the reference view, as in a single-view scene
fwd, robot_yaw, robot_xy, cam_pos, lidar_pos, R_cv = (V[k] for k in ("fwd", "robot_yaw", "robot_xy", "cam_pos",
                                                                    "lidar_pos", "R_cv"))
view_deg, dist, lat = V["view_deg"], V["dist"], V["lat"]
rgb, depth, seg, seg_info, pts, paths, T_wl = (V[k] for k in ("rgb", "depth", "seg", "seg_info", "pts", "paths", "T_wl"))
if len(VIEWS) > 1:                                                   # back to the reference pose (overview, sweep, live)
    place_robot(view_deg, dist, lat)
bay_c = np.array([FACE_X, (ys[AIM] + ys[AIM + 1]) / 2, 1.8])
ov_pos = cam_pos - 2.0 * fwd + np.array([0, -2.5, 2.5])
cam.set_world_poses(positions=[ov_pos.tolist()], orientations=[look_at_wxyz(ov_pos, bay_c)[0]])
for _ in range(40):
    app.update()
overview = cam_sensor.get_data("rgb")[0].numpy()[..., :3].copy()

# ---- sweep: stop-and-scan across the aimed bay, left to right, facing the direction of travel (+y)
sweep = []
if args.sweep:
    sweep_dist = args.sweep_dist or float(lidar_pos[0] - FACE_X)
    sweep_y = np.arange(ys[AIM] - args.sweep_margin, ys[AIM + 1] + args.sweep_margin + 1e-6, args.sweep_step)
    s_fwd = np.array([0.0, 1.0, 0.0])
    for y_s in sweep_y:
        l_pos = np.array([FACE_X + sweep_dist, y_s, CAM_H + LIDAR_DZ])
        r_xy = l_pos[:2] - 0.05 * s_fwd[:2]
        robot.GetAttribute("xformOp:translate").Set(Gf.Vec3d(float(r_xy[0]), float(r_xy[1]), 0.0))
        robot.GetAttribute("xformOp:rotateZ").Set(90.0)
        lidar.set_world_poses(positions=[l_pos.tolist()],
                              orientations=[[float(np.cos(np.radians(45.0))), 0, 0, float(np.sin(np.radians(45.0)))]])
        s_pts, s_paths = grab_scan(lidar_sensor, idmap, skip=2, distinct=True)
        sweep.append(dict(pts=s_pts, paths=s_paths, T=T_world(LIDAR_PRIM), y=float(y_s)))

# ---- labels
objs_by_path = {o["path"]: n for n, o in objs.items()}
path_label = {p: label_of(p, objs_by_path)
              for p in set().union(*(v["paths"] for v in VIEWS), *(sw["paths"] for sw in sweep))}
for v in VIEWS:
    id_to_path = {int(k): q for k, q in (v["seg_info"].get("idToLabels") or {}).items()}
    v["seg_label"] = {k: label_of(q, objs_by_path) for k, q in id_to_path.items() if q.startswith("/")}
names = [n for n in sorted(set(objs) | set(path_label.values()) | {n for v in VIEWS for n in v["seg_label"].values()})
         if n != "robot"]
idx = {n: k for k, n in enumerate(names)}
for v in VIEWS:                                                      # labels; drop the robot's own points
    lab_ = np.array([idx.get(path_label[p], -1) for p in v["paths"]], np.int32)
    v["pts"], v["lab"] = v["pts"][lab_ >= 0], lab_[lab_ >= 0]
    lut = np.full(int(v["seg"].max()) + 1, -1, np.int16)
    for k_, n in v["seg_label"].items():
        if k_ < len(lut) and n in idx:
            lut[k_] = idx[n]
    v["inst"] = lut[v["seg"]]
pts, lab, inst = VIEWS[REF]["pts"], VIEWS[REF]["lab"], VIEWS[REF]["inst"]
for sw in sweep:
    sw["lab"] = np.array([idx.get(path_label[p], -1) for p in sw["paths"]], np.int32)
    sw["pts"], sw["lab"] = sw["pts"][sw["lab"] >= 0], sw["lab"][sw["lab"] >= 0]           # drop the robot's own points

# ---- ground truth
T_wc = VIEWS[REF]["T_wc"]
asked_lv = [(bays_geo[b], bays_geo[b]["levels"][lv]) for b, lv in ASKED]


def visibility(T_wc_, inst_):
    """Per asked level: whole opening in the image; per sign: projected area, visible pixels, readable."""
    vis = {}
    for bg, lv in asked_lv:                                          # is the level's whole opening in the image?
        (y0, y1), z0, z1 = bg["clear_y_range"], lv["support_z"], lv["beam_above_bottom_z"]
        uv, zc = project(np.array([[FACE_X, y, z] for y in (y0, y1) for z in (z0, z1)]), T_wc_, K)
        vis[lv["number"]] = dict(opening_in_view=bool((zc > 0.1).all() and (uv[:, 0] >= 0).all() and (uv[:, 0] < W).all()
                                                      and (uv[:, 1] >= 0).all() and (uv[:, 1] < H).all()),
                                 opening_px=uv.round(1).tolist())
    n_pix_ = np.bincount(inst_[inst_ >= 0].ravel(), minlength=len(names))
    signs_ = {}
    for bg in bays_geo:                                              # sign readability (all bays)
        for lv in bg["levels"]:
            sg = lv["sign"]
            uv, zc = project(np.array(sg["corners_world"]), T_wc_, K)
            inside = bool((zc > 0.1).all() and (uv[:, 0] >= 0).all() and (uv[:, 0] < W).all() and (uv[:, 1] >= 0).all()
                          and (uv[:, 1] < H).all())
            area = 0.5 * abs(np.dot(uv[:, 0], np.roll(uv[:, 1], 1)) - np.dot(uv[:, 1], np.roll(uv[:, 0], 1)))
            px = int(n_pix_[idx[sg["name"]]]) if sg["name"] in idx else 0
            signs_[sg["name"]] = dict(center_px=uv.mean(0).round(1).tolist(), projected_area_px=round(area),
                                      visible_px=px, readable=bool(inside and px >= 0.6 * area and area >= 400))
    return vis, signs_


for v in VIEWS:
    v["vis"], v["signs"] = visibility(v["T_wc"], v["inst"])
vis, signs_ref = VIEWS[REF]["vis"], VIEWS[REF]["signs"]
for _, lv in asked_lv:
    lv.update(vis[lv["number"]])
for bg in bays_geo:
    for lv in bg["levels"]:
        lv["sign"].update(signs_ref[lv["sign"]["name"]])
n_lidar = np.bincount(lab, minlength=len(names)); n_pix = np.bincount(inst[inst >= 0].ravel(), minlength=len(names))
for _, lv in asked_lv:
    for q in lv["questions"]:
        q["level_opening_in_view"], q["sign_readable"] = lv["opening_in_view"], lv["sign"]["readable"]
        q["view_angle_deg"], q["camera_to_face_m"] = round(view_deg, 2), round(dist, 3)
        if len(VIEWS) > 1:                                           # every view: image and visibility
            q["views"] = [dict(view=k + 1, image=f"{q['scene']}/view_{k + 1}/rgb.png", view_angle_deg=round(v["view_deg"], 2),
                               camera_to_face_m=round(v["dist"], 3),
                               level_opening_in_view=v["vis"][lv["number"]]["opening_in_view"],
                               sign_readable=v["signs"][lv["sign"]["name"]]["readable"]) for k, v in enumerate(VIEWS)]
            q["reference_view"] = REF + 1
objects = []
for n, o in sorted(objs.items()):
    if o["category"] == "bay_sign":
        lo, hi = o["aabb"]; c, s, R = (lo + hi) / 2, hi - lo, np.eye(3)
    else:
        c, s, R = obb(o["prim"]); lo, hi = o["aabb"]
    objects.append(dict(name=n, category=o["category"], asset=o["asset"], footprint=o.get("footprint"),
                        center=np.round(c, 4).tolist(), size=np.round(s, 4).tolist(), R=np.round(R, 5).tolist(),
                        aabb_min=np.round(lo, 4).tolist(), aabb_max=np.round(hi, 4).tolist(),
                        lidar_points=int(n_lidar[idx[n]]) if n in idx else 0, image_pixels=int(n_pix[idx[n]]) if n in idx else 0))
questions = [q for _, lv in asked_lv for q in lv["questions"]]
scene = dict(scene=f"scene_{i:03d}", seed=[args.seed, i], env=ENV, generator="isaac_sim/sim_firecode_racks.py",
             rules=dict(transverse_flue_min_in=FLUE_IN, load_to_upright_min_in=UPRIGHT_IN,
                        categories={"fits": "slack >= 1.5 in", "code_trick": "-4.5 <= slack <= -1.5 and physical >= 2 in",
                                    "code_violation": "slack < -4.5 and physical >= 2 in", "no_physical": "physical <= -2 in"},
                        note="slack = max over gaps of (gap - w - required clearances); physical = max over gaps of (gap - w); "
                             "inches; y_in measured from the target bay's left upright face as seen from the aisle"),
             frame_depth_in=FRAME_DEPTH_IN, pallet_height_in=DECK_IN, bays=bays_geo, target_bay=AIM,
             asked_levels=[[b, lv] for b, lv in ASKED], margins_in=dict(flue=MARGINS[0], upright=MARGINS[1]) if MARGINS else TIGHT,
             robot=dict(base_world=[float(robot_xy[0]), float(robot_xy[1]), 0.0], yaw_deg=robot_yaw,
                        lidar_to_rack_face=round(dist, 3), lateral_offset=round(lat, 3), view_angle_deg=round(view_deg, 2),
                        view_angle_note="angle between the camera axis and the rack face normal; + = robot on the +y side",
                        model="NVIDIA Nova Carter + mast"),
             camera=dict(K=K.tolist(), T_world_cam=T_wc.round(6).tolist(), width=W, height=H, hfov_deg=HFOV,
                         pitch_up_deg=float(np.degrees(PITCH)), convention="OpenCV (x right, y down, z forward)"),
             lidar=dict(model="Ouster OS0 REV7 128ch 10Hz 1024 (Isaac RTX LiDAR)", T_world_lidar=T_wl.round(6).tolist(),
                        frame="x forward, y left, z up", n_points=int(len(pts))),
             lidar_sweep=dict(file="lidar_sweep.npz", n_scans=len(sweep), step_m=args.sweep_step,
                              margin_m=args.sweep_margin, lidar_to_rack_face_m=round(sweep_dist, 3), robot_yaw_deg=90.0,
                              y_world=[round(sw["y"], 4) for sw in sweep], n_points=[int(len(sw["pts"])) for sw in sweep],
                              note="stop-and-scan across the aimed bay, left to right (-y to +y), facing +y; npz: points "
                                   "(N, 3) in each scan's LiDAR frame, scan (N,) scan index, labels (N,) into label_names, "
                                   "T_world_lidar (S, 4, 4) true poses") if sweep else None,
             label_names=names, label_note="lidar_labels.npy and instance.npy index label_names; 'env/<prim>' = building",
             objects=objects)
scene["rack_style"] = dict(STYLE, shelf_z_m=[round(float(z), 4) for z in SHELF_Z], bay_beam_in=plan[AIM]["beam_in"])
scene["robot"]["T_world_base"] = VIEWS[REF]["T_wb"].round(6).tolist()


def inv(T):
    Ti = np.eye(4); Ti[:3, :3] = T[:3, :3].T; Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


if len(VIEWS) > 1:
    # true poses of every view, and the relative transforms between them: T_a_b maps coordinates in frame b to
    # frame a (p_a = T_a_b p_b), T_a_b = inv(T_world_a) T_world_b
    scene["views"] = [dict(view=k + 1, dir=f"view_{k + 1}", reference=k == REF, view_angle_deg=round(v["view_deg"], 2),
                           camera_to_face_m=round(v["dist"], 3),
                           robot=dict(base_world=[float(v["robot_xy"][0]), float(v["robot_xy"][1]), 0.0],
                                      yaw_deg=float(v["robot_yaw"]), T_world_base=v["T_wb"].round(6).tolist()),
                           T_world_cam=v["T_wc"].round(6).tolist(), T_world_lidar=v["T_wl"].round(6).tolist(),
                           T_base_cam=(inv(v["T_wb"]) @ v["T_wc"]).round(6).tolist(),
                           T_base_lidar=(inv(v["T_wb"]) @ v["T_wl"]).round(6).tolist(),
                           n_lidar_points=int(len(v["pts"])),
                           asked_levels={n: dict(opening_in_view=x["opening_in_view"]) for n, x in v["vis"].items()},
                           signs_readable={n: x["readable"] for n, x in v["signs"].items()})
                      for k, v in enumerate(VIEWS)]
    rel = {}
    for a_ in range(len(VIEWS)):
        for b_ in range(len(VIEWS)):
            if a_ != b_:
                for fr, key in (("base", "T_wb"), ("cam", "T_wc"), ("lidar", "T_wl")):
                    rel[f"T_{fr}{a_ + 1}_{fr}{b_ + 1}"] = (inv(VIEWS[a_][key]) @ VIEWS[b_][key]).round(6).tolist()
    scene["view_transforms"] = rel
    scene["view_note"] = ("views 1..n: view_<k>/ holds rgb.png, depth.npy, instance.npy, lidar.npy (LiDAR frame), "
                          "lidar_labels.npy; the reference view's files are linked at the scene's top level and its poses "
                          "are scene.json's camera / lidar / robot. Frames: base = robot base (x forward, z up, on the "
                          "floor), cam = OpenCV camera, lidar = x forward, y left, z up. view_transforms T_a_b: p_a = T_a_b p_b")
out = out_root / f"scene_{i:03d}"; out.mkdir(exist_ok=True)
Image.fromarray(overview).save(out / "overview.png")
FILES = ("rgb.png", "depth.npy", "instance.npy", "lidar.npy", "lidar_labels.npy")


def save_view(d, v):
    Image.fromarray(v["rgb"]).save(d / "rgb.png")
    np.save(d / "depth.npy", v["depth"]); np.save(d / "instance.npy", v["inst"])
    np.save(d / "lidar.npy", v["pts"]); np.save(d / "lidar_labels.npy", v["lab"])


if len(VIEWS) > 1:
    for k, v in enumerate(VIEWS):
        (out / f"view_{k + 1}").mkdir(exist_ok=True)
        save_view(out / f"view_{k + 1}", v)
    for f in FILES:                                                  # reference view at the top level (relative links)
        (out / f).unlink(missing_ok=True)
        (out / f).symlink_to(f"view_{REF + 1}/{f}")
    pose_keys = ("view", "reference", "view_angle_deg", "camera_to_face_m", "robot", "T_world_cam", "T_world_lidar",
                 "T_base_cam", "T_base_lidar")
    (out / "poses.json").write_text(json.dumps(dict(views=[{k: v[k] for k in pose_keys} for v in scene["views"]],
                                                    view_transforms=scene["view_transforms"], note=scene["view_note"]),
                                               indent=1))
else:
    save_view(out, VIEWS[0])
if sweep:
    np.savez_compressed(out / "lidar_sweep.npz", points=np.concatenate([sw["pts"] for sw in sweep]),
                        scan=np.concatenate([np.full(len(sw["pts"]), k, np.int16) for k, sw in enumerate(sweep)]),
                        labels=np.concatenate([sw["lab"] for sw in sweep]),
                        T_world_lidar=np.stack([sw["T"] for sw in sweep]).astype(np.float64))
(out / "scene.json").write_text(json.dumps(scene, indent=1))
(out / "questions.json").write_text(json.dumps([q for q in questions if q["level_opening_in_view"] and q["sign_readable"]],
                                         indent=1))
preview(out, rgb, overview, asked_lv,
        [(f"view {k + 1}: {v['view_deg']:+.0f} deg, {v['dist']:.2f} m" + (" (reference)" if k == REF else ""), v["rgb"],
          v["signs"]) for k, v in enumerate(VIEWS)] if len(VIEWS) > 1 else None)
msg = (f"scene_{i:03d}: " + (f"views {[round(v['view_deg']) for v in VIEWS]} deg, {[round(v['dist'], 2) for v in VIEWS]} m"
                             if len(VIEWS) > 1 else f"view {view_deg:+.1f} deg, {dist:.2f} m")
       + f" | style {STYLE['kind']} | bays {[b['beam_in'] for b in plan]} in | target levels "
       f"{[(lv['number'], lv['design']['category'], len(lv['loads']), lv['opening_in_view'], lv['sign']['readable']) for _, lv in asked_lv]} | questions "
       f"{[(q['category'], q['answer'], q['slack_in']) for q in questions]} | LiDAR {len(pts)}"
       + (f" + sweep {len(sweep)} scans" if sweep else "") + f" ({time.time() - t0:.0f}s)")
print(msg); print(msg, file=log, flush=True)
if args.live is not None:
    ht = getattr(getattr(cam_sensor, "_hydra_texture", None), "hydra_texture", None)

    def cam_updates(on):                                             # render the robot camera only when it is read
        if hasattr(ht, "set_updates_enabled"):
            ht.set_updates_enabled(bool(on))

    def cam_pose(xy, yaw):                                           # the dataset camera's mount on the robot
        f = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        p = np.array([xy[0], xy[1], 0.0]) + 0.05 * f + [0, 0, CAM_H]
        q, R = look_at_wxyz(p, p + f * np.cos(PITCH) + [0, 0, np.sin(PITCH)])
        T = np.eye(4); T[:3, :3] = R; T[:3, 3] = p
        return [float(v) for v in q], T

    import teleop_rack
    teleop_rack.run(json.loads(args.live), app=app, stage=stage, robot=robot, lidar=lidar, lidar_sensor=lidar_sensor,
                    T_world_lidar=T_wl, robot_xy=robot_xy, robot_yaw_deg=robot_yaw, scene=scene, face_x=FACE_X, out=out,
                    cam=cam, cam_sensor=cam_sensor, cam_updates=cam_updates, K=K, cam_pose=cam_pose)
app.close()
