# Decisions and assumptions

Each item: the choice, why, and when. These feed the report's problem statement, methods and limitations.
Add new items at the bottom of the relevant section; if one is reversed, strike it and add the replacement with a date.

## Problem definition
- **Task:** "How many more boxes of the same size fit on this pallet, in a single layer?" Answer is an integer.
  *Why:* a metric question that pointing alone cannot answer; a clean ground truth. (2026-11-19)
- **All boxes on a pallet are identical and their size is known** (the robot knows the box it wants to place).
  (2026-11-19)
- **Ground truth = number of empty slots** on a slot grid (slot = box + 2–4 cm spacing), so an empty slot always
  fits exactly one box and gaps between boxes never do. *Limitation:* rotated packing across adjacent empty slots
  is not considered. (2026-11-19)
- **Scope narrowed to pallets** (single- and multi-pallet scenes); cube, shelf, KITTI and STaR work dropped.
  (2026-11-20)
- **Study design:** four front ends — oracle pixels, RoboPoint/Molmo points, plain SAM, VLM-prompted SAM — feeding
  one fixed LiDAR backend, so errors can be attributed to the front end. (2026-11-20)

## Simulation (details: `scene_simulation.md`)
- **Blender + Cycles images, BVH ray-cast LiDAR** against the exact geometry. *Why:* exact ground truth, cheap to
  vary; no public dataset has "how many more fit" labels. (2026-11-19)
- **LiDAR: OS0-128-like (±45°, 128 × 1024), σ = 1 cm range noise, 25 cm directly above the camera, level.** *Why:*
  the ±22.5° OS1 can't see a pallet on the floor from 2–3 m; 25 cm is within real stacked rigs (KITTI ≈ 8 cm,
  nuScenes ≈ 30 cm vertical offset). (2026-11-19)
- **Idealised sensors:** pinhole camera without distortion; LiDAR returns from every surface, thin beams, perfect
  calibration, static scene. *Limitation to state in the report.* (2026-11-20)
- **Coverage control** for multi-pallet scenes: good = every empty slot ≥ 0.75 of its 3×3 sub-cells seen by LiDAR
  points the camera also sees; partial / hard labelled separately. (2026-11-19)

## LiDAR backend (details: `lidar_backend.md`)
- **Oracle seeds** = up to 5 camera-visible points per empty slot — upper bound for any front end. (2026-11-19)
- **PLANE_TOL 1.5 cm** (between 1 cm noise and the 2.2 cm slat-gap drop); **LINK_DIST 15 cm** (ring spacing 8–12 cm);
  **MIN_SEED_POINTS 10** (fewer gave nonsense RANSAC planes); **OBSTACLE_H 4 cm** (4× noise). (2026-11-19)
- **Footprint = min-area rectangle around deck + boxes on it** (deck alone fails under diagonal shadows). (2026-11-19)
- **Per-side edge evidence** with located / bracketed / blocked / unknown, so uncertainty about the edge can flow
  into an upper bound. (2026-11-19)
- **Occupancy: 2 cm cells; beam-pair free-space fill** assuming no object between two adjacent-channel deck hits
  (beam ≤ ~11 cm above the deck there; boxes ≥ 20 cm). Free space only. (2026-11-19)
- **Wall estimation** (suggested 2026-11-19): not implemented — the scenes have no walls near pallets.

## Evaluation
- **Surface score = F@2cm** against the **LiDAR-visible** deck (ray-cast from `scene.json`), deck treated as solid,
  both sides sampled at 1 cm by area. *Why:* bounded, scale-free, one number covering extent and height; Wasserstein
  needs equal mass and depends on pallet size and density; Chamfer is unbounded. τ = 2 cm ≈ 2× noise. (2026-11-20)
- **No estimate → score 0**, and report both "all pallets" (system) and "with an estimate" (backend). (2026-11-20)
- **Point landing** judged by tracing the camera ray through the true scene (first hit + "aims at an empty slot").
  (2026-11-21)
- *Open:* ignore sub-box-width slivers in surface recall (opening of the ground truth)? (2026-11-20)

## Process
- **Every run writes its own folder** `results/<date_time>_<name>/` with `command.txt` (command, cwd, code md5);
  scene folders hold only simulation data. **Notes:** dated log entries + this file + `README.md`. (2026-11-21)

## Zone scenes (2026-11-22)
- **Sign order permuted** in zone scenes 001–005 (every non-alphabetical order), so "zone A = left" cannot pass for
  reading the signs. *Why:* scene_000 (ABC) could not separate the two. (2026-11-22)
- **Zone-scene layouts are loaded from the wall side forward** (`--slot_check` / `front_open`): no empty slot behind
  a box as seen from the camera. *Why:* a frontal camera cannot see such slots (3/5 scenes failed coverage without
  it). *Limitation:* not every real pallet is loaded this way. (2026-11-22)

## STaR-style set-of-mark baseline (2026-11-22)
- **Follow STaR's perception front end as written** (Tag2Text swin_14m with its deleted tags, STaR's add / remove
  class lists, Grounding DINO 0.25 / 0.25, NMS 0.5, TAP ViT-L + merged_2560, STaR's contour + number drawing and its
  set-of-mark sentence). *Why:* it is meant as a baseline from the literature, so we keep its choices, even ones we
  would change ourselves (floor / wall / group masks are kept; labels go at box centres).
- **Deviations, kept to what was needed to run it here:**
  - HF Grounding DINO (same SwinT-OGC weights; the original needs a CUDA build);
  - TAP gets BGR as its authors intend (STaR passes RGB);
  - SDPA shim for flash-attn;
  - two import / generate patches for transformers 4.57.
- **Scoring a mark:** strict = mask box IoU ≥ 0.5 with the pallet's (deck + load) or sign's projected box.
  - Revised after the first run: a mask ≥ 80 % inside a pallet's box is that pallet if Grounding DINO labelled it
    "pallet", otherwise a box on it.
  - Both are reported. *Why:* a mask of the pallet base without its boxes is the pallet, but fails IoU against the
    deck + load box (scene_002).
- **GPT-4o answers from the annotated image only**, temperature 0, JSON reply.


## Isaac Sim shelf scenes (2026-11-23)
- **Isaac Sim 6.2 (pip, own env `isaac_sim/env`) for the shelf scenes** instead of extending the Blender pipeline.
  *Why:* the user asked for Isaac Sim; it gives warehouse assets (rack kit, pallets, boxes, Nova Carter) and
  vendor LiDAR models.
- **RTX LiDAR (Ouster OS0-128, 1024 col) instead of an exact ray cast.** It keeps the OS0 geometry of section 3,
  so the backend's assumptions carry over. *Trade-off:* the returns are the sensor model's (noise, material
  response), so they are not exact geometry. Labels still come from per-return object IDs.
- **Robot faces the target bay squarely from 3.2–4.2 m; camera 1.0 m, LiDAR 1.25 m.** *Why:* the user specified
  squarely. At this height and distance, all three levels (top of the top-level opening ≈ 3.8 m) fall inside the
  OS0's ±45° and the camera's 90° × 74° view. *Limitation:* the top level is seen from below.
- **One box size per scene** (the task says boxes of the same size) and **grid capacity with 8 cm clearance under
  the beam above**.
- **No-pallet positions count 0 free boxes** (boxes need a pallet). *Revisit* if the task should also count
  pallets that could still be added.
- **Partial pallets are filled by random supported columns** (not front-to-back). *Why:* this covers both easy and
  occluded cases. It differs from the zone scenes, which load from the wall side forward.
- **Keep the camera-visibility (z-buffer) test in the LiDAR backend** (2026-12-01). *Why:* dropping it to simplify
  `camera.py` cost nothing with one scan but, with the sweep, put hidden post / shelf points on the upright masks,
  moving the left edges up to 0.8 in inwards and adding 2 wrong "no" verdicts on 57 questions
  (`log/2026-12-01_visibility_ablation.md`).
- **Each LiDAR scan is matched only to the masks of the image taken with it** (2026-12-01, user's call). Each image
  gets its own SAM 3 masks and GPT pick; the backend estimates each cube edge per view and keeps the median; scans
  without an image only feed the occupancy grid. *Why:* the camera at the same pose sees what its scan sees, so hidden
  points from other poses never reach the masks. *Cost:* sweep scans no longer narrow the cube (sweep datasets:
  correct 28 → 22, wrong 2 → 1, `log/2026-12-01_per_view_pairing.md`).
- **No "uprights" fallback for a missing beam** (2026-12-01, user's call). A lower / upper bound no view shows is an
  error (no verdict), not the foot / top of the upright masks. *Why:* uprights span the whole rack, so the fallback
  put the edge at the rack top or floor: 1.3–3.1 m off in all 3 cases seen, and a too-tall cube can give a wrong sure
  "yes" (`log/2026-12-01_drop_uprights_fallback.md`).
- **Scans are fused at their true poses; no odometry noise, no ICP** (2026-12-01, user's call). Results come from the
  standalone dataset views; `teleop_rack.py` is kept for the demo video and also uses true poses. *Why:* the paper's
  claims are about the bay-fit pipeline, not localization; registration added code and failure modes the numbers
  don't need. ICP is in commit 3e026d92 if real-robot data needs it (`log/2026-12-01_true_poses_only.md`).
- **The floor plane is fitted to every floor-mask LiDAR point** (2026-12-02, user's call: warehouse floor assumed
  flat). No region around the opening. *Why:* simpler; on the sweep eval no verdict changed and the floor bound moved
  ≤ 0.26 in (`log/2026-12-02_floor_plane_all_points.md`). Revisit for uneven real floors.
