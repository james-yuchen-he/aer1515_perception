# LiDAR backend — method reference

## Current backend: rack-bay clearance check (2026-12-01)

Entry point `lidar_backend/clearance_check.py` → `check_clearance(views, cargo)`; callers use
`import clearance_check as cc` and `cc.<name>` (the module's `__all__` lists the public API). A `View` is one robot
stop: its LiDAR scan and, if an image was taken with it, that camera and the masks picked in that image; each scan
is matched only to its own image's masks, each cube edge is the median of its per-view estimates, and scans without
an image only feed the occupancy grid (2026-12-01, `log/2026-12-01_per_view_pairing.md`). Single image:
`one_image_views(scans, K, T_world_cam, query)`. One module per step:

| module | step | main functions |
|---|---|---|
| `bay_cube.py` | views (`View`) · 1. front plane (vertical RANSAC through every view's beam points) · 2. bay cube (opening between the four boundaries, per-view edges → median, extruded by the bay depth) | `View`, `one_image_views`, `estimate_front_plane`, `bay_cube` → `BayCubeBuilder` (one method per edge), `BayCube`, `EdgeEstimates`; per-view geometry `upright_inner_edge`, `beam_edge`, `floor_height` |
| `occupancy.py` | 3. top-down UNKNOWN / FREE / OCCUPIED grid of the cube from every scan's rays (2D ray casting) | `occupancy_grid_2d` |
| `fit_check.py` | 4. height check + footprint search with NFPA 13 flue / upright clearances → fits / does not fit / not sure | `fit_verdict`, `placements`, `get_load_top_height` |
| `camera.py` | LiDAR points ↔ image masks (projection, z-buffer visibility, pixels cast onto a plane) | `camera_view`, `points_in_mask`, `pixels_on_plane` |
| `params.py` | every tuning constant, grouped by step, with its justification | — |
| `scan_fusion.py` | multi-scan input: every scan in the map frame at its true pose, with its sensor origin (no odometry noise or ICP since 2026-12-01) | `LidarScan`, `apply` |

The method details are in each module's docstring. Refactored from one 673-line `clearance_check.py` on 2026-12-01
with bit-identical outputs (log `log/2026-12-01_lidar_backend_refactor.md`).

---

## Archived: pallet-deck surface backend (before 2026-12-01)

Everything below describes the deck-surface backend, now in `archive/lidar_backend/` (paths below are pre-archive).

Turns pixel proposals (currently oracle seeds) plus the LiDAR scan into a deck plane, a pallet footprint with
per-side edge evidence, a top-down occupancy grid, and a surface score. Code: `lidar_backend/` (system Python, from
the project root). Works on the multi-pallet scene format (`scene.json` with a `pallets` list); the single-pallet
scenes in `pallet_scenes/` use the older format and are not read by these scripts yet.

| script | does | output (run folder) |
|---|---|---|
| `surface_ransac.py` | steps 0–8 below: seeds → plane → surface → rectangle → side evidence, + scoring | `surface_ransac_results.json`, `surface_ransac_p<k>.png` |
| `occupancy_grid.py` | FREE / OCCUPIED / UNKNOWN grid per pallet, + scoring | `occupancy_results.json`, `occupancy_p<k>.npz/png` |
| `eval_surface.py` | F-score of the FREE surface against the LiDAR-visible deck | `surface_eval_results.json`, `surface_eval_p<k>.png` |
| `points_to_surface.py` | same backend seeded by a pointing model's pixels (`estimate_from_seeds`), scored per scene against the best-matching pallet, with the oracle baseline | `points_to_surface.json`, `points_to_surface.png`, `sheet.png` |
| `masks_to_surface.py` | same backend seeded by segmentation masks (eroded 3 px, 6 px seed grid), one estimate per mask, scored per pallet with the oracle baseline | `masks_to_surface.json`, `masks_to_surface.png`, `sheet.png` |

Each script writes a new folder `results/<date_time>_<name>/` (see `run_dir.py`); `--run DIR` overrides it.

---

## Surface and boundary (`surface_ransac.py`)

| step | function | what it does | key parameter |
|---|---|---|---|
| 0 | `oracle_seeds` | up to 5 deck points per empty slot (centre + 4 points halfway to the corners), kept only if the camera sees them (ray–box test against the true boxes). **Stands in for a perfect pointing model.** | — |
| 1 | `seed_neighbours` | LiDAR points projecting within 12 px of a seed pixel; keep the front-most surface (within 30 cm of the nearest), because the LiDAR (25 cm higher) sees past box edges the camera can't | `SEED_RADIUS_PX = 12`, `FRONT_BAND = 0.3 m` |
| 2 | `ransac_plane` | 300 random 3-point planes over the seed neighbours; keep the one with most points within 1.5 cm; normal flipped up. Fewer than 10 seed neighbours → "not enough LiDAR support", no estimate | `PLANE_TOL = 1.5 cm`, `MIN_SEED_POINTS = 10` |
| 3 | `grow_surface` | all LiDAR points on that plane, kept if linked to the seed points by chains of < 15 cm steps (connected components). Separates pallets that share the 0.144 m deck height | `LINK_DIST = 0.15 m` |
| 4 | `refit` | least-squares (SVD) plane through the surface points | — |
| 5 | `evaluate` | truth: height error at the pallet centre, tilt, share of points on this pallet's deck, free-deck coverage | — |
| 6 | `objects_on_surface`, `fit_rectangle` | points > 4 cm above the plane, clustered (15 cm links), clusters touching the deck (a point ≤ 8 cm horizontally from a deck point and ≤ 0.5 m above it, `TOUCH_MAX_H`, added 2026-11-21 after a ceiling counted as touching) = boxes on it. Min-area rectangle (0.5° steps over 0–90°) around deck + box points = pallet footprint | `OBSTACLE_H = 4 cm` |
| 7 | `side_evidence` | per side, points in a strip up to 1 m beyond it (5 cm trimmed at each end), 3rd-nearest point decides: lower point (> 5 cm below) within 6 cm → **edge located**; farther → **edge bracketed** (true edge between last deck point and first lower point); object first → **blocked**; nothing → **unknown** | `DROP = 5 cm`, `EDGE_TIGHT = 6 cm`, `END_MARGIN = 5 cm`, `K_EVIDENCE = 3`, `LOOK_OUT = 1 m` |
| 8 | `evaluate_boundary` | truth: angle error (mod 90°), per-side position error, true edge inside the bracket?, rectangle precision / recall | `EDGE_TOL = 2 cm` scoring slack |

Why `PLANE_TOL = 1.5 cm`: between the 1 cm LiDAR range noise and the 2.2 cm drop to the stringers seen through
the slat gaps. Why rectangle on deck **+ boxes**: the visible deck alone is often cut diagonally by box shadows,
which rotated the min-area rectangle by 30–40°; a "boundary points line up" orientation was worse (scan rings form
lines too) and was reverted.

## Occupancy grid (`occupancy_grid.py`)

Grid in the fitted rectangle's frame (a, b), 2 cm cells (`CELL`); widened on "edge bracketed" sides by the gap.
- **OCCUPIED:** cells holding a box point, morphological closing (`CLOSE_CELLS = 4`, i.e. 8 cm, scipy's default
  cross element → diamond), then `binary_fill_holes`.
- **FREE:** cells holding a deck point **or** lying on the segment between two deck hits from neighbouring channels
  in the same LiDAR column (`deck_between_beams`, pairs < 0.4 m apart, `MAX_BEAM_GAP`), then the same closing, minus
  OCCUPIED. Justification: a box standing between the two hits would have blocked the farther beam (the beam passes
  ≤ ~11 cm above the deck there; boxes are ≥ 20 cm). Free space only — never applied to box tops.
- **UNKNOWN:** everything else (shadows, the bracketed strips, unbridged gaps).

Known artefact: closing with a diamond element fills inside corners between boxes with a 45° triangle (8 cm legs,
up to ~15 cm with stray side hits), and OCCUPIED overrides FREE → a "notch" in the free region next to boxes
(log 2026-11-20). Candidate fixes (not applied): square element; extend the beam-pair rule to "deck hit followed
by a low hit on a box side"; or fit box-sized rectangles to each object cluster.

## Surface score (`eval_surface.py`)

- **Ground truth:** 1 cm samples on the deck top (treated as solid; slat gaps ignored), kept if not under a box,
  inside the LiDAR's field of view (elevation ≥ −45°) and not hidden from the LiDAR by any box on any pallet
  (segment–box slab test). Computed exactly from `scene.json`.
- **Estimate:** FREE cells split into 2×2 samples (1 cm), lifted onto the fitted plane (so a wrong height is wrong
  everywhere).
- **Metric:** precision / recall / F at τ = 1, 2, 5 cm (3D nearest neighbour); headline **F@2cm**. Pallets with
  no estimate score 0; summaries are reported both over all pallets and over pallets with an estimate.
- Why not Wasserstein / Chamfer: they need equal mass or are unbounded in metres, depend on pallet size and point
  density, and don't read as "found / missed / wrong" (discussion 2026-11-20, see `decisions.md`).

## Known failure modes (as of 2026-11-21)
- **Wrong surface, undetected:** scene_009 P1 (hard view) — seed neighbours are all box tops, plane 20.8 cm too high;
  everything downstream is wrong; surface F = 0.
- **Too few LiDAR points:** 3 hard-view pallets (008 P2, 008 P3, 014 P1) → no estimate (guard working).
- **No camera-visible empty slot:** 7 pallets → no oracle seed, no estimate.
- **Tilted plane:** scene_008 P1 (1 seed, 11 points): 3.8 cm height error.
- **Rotated rectangle:** scene_011 P3, 11° (thin visible strip).
- **Small seed patch → tilted plane → under-grown surface** (found 2026-11-21 with RoboPoint seeds): RANSAC on a
  16–44 cm patch tilts 1.3–7.5°, and the single grow pass keeps only points within 1.5 cm of that plane. Oracle
  seeds mostly hid this (except scene_012). Fix proposed: iterate refit → regrow.
- **Thin free strips missed:** 2–5 cm margins and gaps between boxes are eaten by box masking/closing — lowers
  surface recall, irrelevant for placing boxes.
