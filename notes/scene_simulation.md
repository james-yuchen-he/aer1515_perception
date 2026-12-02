# Simulated pallet scenes

How the pallet datasets are generated: scene model, camera, LiDAR sensor assumptions and the point-cloud simulation.
Code: `scene_sim/` (run in the `blender` conda env, from the project root).

| file | role |
|---|---|
| `scene_sim/blender_common.py` | shared Blender helpers: materials, `cuboid`, `render` (Cycles), `simulate_lidar`, `camera_visible` |
| `scene_sim/sim_pallet.py` | single-pallet scenes → `blender_scenes/pallet_scenes/` |
| `scene_sim/sim_pallet_multi.py` | 1–4 pallets per scene, coverage-controlled camera → `blender_scenes/pallet_multi_scenes/`; `add_pallet` builds one pallet + its boxes (shared) |
| `scene_sim/sim_warehouse.py` | warehouse room with racks of labelled goods + 1–2 pallets in the middle → `blender_scenes/warehouse_scenes/` (section 8) |
| `scene_sim/floor_markings.py` | painted floor markings for the warehouse scenes (`--markings`; section 8.1) |
| `scene_sim/sim_zones.py` | 3 or 4 pallets against a wall under "ZONE A/B/C(/D)" signs, any sign order, no racks → `blender_scenes/zone_scenes/`, `blender_scenes/zone4_scenes/` (section 9) |

Task the scenes are built for: *"How many more boxes of the same size fit on the pallet, in a single layer?"*

---

## 1. Scene model

**World frame:** z up, floor at z = 0, metres.

**Pallet** (wooden, built from boxes): every mesh is an axis-aligned cuboid in the pallet frame.
- Top deck: 5 slats (7 if the pallet is ≥ 1 m wide) running along the pallet length, 22 mm thick, 3 cm gaps between
  slats. **Deck top at z = 0.144 m** (`DECK_TOP`).
- Under the deck: 3 cross stringers, 3 × 3 blocks (0.10 × 0.14 × 0.078 m), 3 bottom boards. So the deck surface is
  14.4 cm above the floor, and the pallet sides show slat ends / blocks / open pockets.

**Boxes on a slot grid** (`sample_layout`):
- Grid: 2–4 columns × 2–3 rows.
- One box size per pallet: width, depth ∈ U(0.28, 0.42) m, height ∈ U(0.20, 0.35) m. All boxes on a pallet are identical.
- Slot pitch = box size + spacing (spacing ∈ U(2, 4) cm); 2–5 cm margin around the grid. The pallet size follows from
  the grid: length = cols·(w + sp) + 2·margin, width likewise.
- A random subset of slots is filled (at least one box, at least one empty slot). Each box is jittered ±1 cm in x/y
  and has a 5 cm tape strip on top.
- **Ground truth:** `answer` = number of empty slots. Because slots are one box plus a few cm, an empty slot always
  fits exactly one box and the gaps between boxes never do.
  (Not checked: whether a *rotated* packing across several adjacent empty slots could fit one extra box when w ≈ d.
  The ground truth assumes boxes stay on the slot grid.)

**Surroundings:** a 30 × 30 m floor (noise-textured concrete), and distant walls so the image background and the LiDAR
are not empty: two walls at y = ±6 m (single-pallet) or four walls at ±10 m (multi-pallet), 5 m tall. No ceiling,
no other clutter.

**Lighting:** overhead 2 m area lights at 4.5 m height (3 in a row, 120 W each, single-pallet; a 3 × 3 grid at 70 W,
multi-pallet), a weak sun (0.6) and a dark world colour. Lighting only affects the RGB image, not the LiDAR.

### Multi-pallet layout (`sim_pallet_multi.py`)
- Number of pallets per scene: 1 / 2 / 3 / 4 with probability 0.20 / 0.35 / 0.30 / 0.15.
- Each pallet uses an independent `sample_layout` (own box size, grid and fill), with pallets limited to ≤ 2.0 m long
  (≤ 1.5 m when there are 3–4 pallets).
- Positions: random, non-overlapping (bounding circles + 25 cm clearance), in a square that grows until all fit.
  **Yaw:** U(0, π) per pallet.
- Built by making each part at the origin and then setting its location and yaw (`cuboid` bakes its own transform).

---

## 2. Camera

- **Pinhole, no lens distortion, 960 × 720 px, 60° horizontal FOV** (f ≈ 831 px, principal point at the image centre).
- Rendered with **Blender Cycles** (GPU / OptiX, 64 samples, denoised, AgX view transform).
- Pose stored as `scene.json → camera.T_world_cam` (camera → world, **OpenCV convention**: x right, y down, z forward),
  intrinsics as `camera.K`. Upright camera (no roll).

**Single-pallet viewpoints:** azimuth U(0, 2π) around the pallet, horizontal distance U(2.0, 3.0) m, height
U(1.4, 2.0) m, looking at (0, 0, 0.2).

**Multi-pallet viewpoints** (`sample_camera`), aimed at the centre of the pallet group (at 0.15 m height), with
`rg` = radius of the group:
- *good* views: height U(1.3, 2.2) m, horizontal distance 0.7·rg + (height + 0.25)·U(0.9, 1.4). The second term keeps
  the nearest pallets outside the LiDAR's blind cone (section 3).
- *hard* views: low and far, height U(0.9, 1.4) m, distance U(1.2, 2.0)·rg + 1 m.
- Then a random pan (±0.35 rad) and tilt (±0.22 rad) so the pallets land in different parts of the image.
- **Frame check:** all deck corners (at floor and deck height) and all box-top corners must project inside the image
  with a 25 px margin. Otherwise the camera is resampled (up to 500 tries).

---

## 3. LiDAR sensor assumptions

| property | value | real-sensor reference |
|---|---|---|
| model | spinning multi-beam LiDAR, **Ouster OS0-128-like** | OS0-128: 128 ch, 90° vertical FOV |
| channels (rows) | **128**, elevations **evenly spaced** over **−45° … +45°** (≈ 0.71° apart) | real units may space beams non-uniformly |
| columns | **1024** azimuths over 360° (≈ 0.35° apart) | OS0 1024 × 10 Hz mode |
| total beams | 131,072 per scan (one full rotation) | |
| max range | 40 m | OS0 is a short-range sensor (~35–50 m) |
| range noise | Gaussian, **σ = 1 cm**, along the beam only (`--noise`) | Ouster spec ~±1–3 cm |
| mounting | **25 cm directly above the camera** (no horizontal offset), **level** (no roll / pitch) | stacked camera + LiDAR on a mast, cf. KITTI ≈ 8 cm, nuScenes ≈ 30 cm vertical offset |
| heading (yaw) | single-pallet: faces the pallet centre; multi-pallet: the camera's viewing direction projected onto the floor | only defines the LiDAR frame; the scan is 360° either way |
| calibration | exact; `T_world_lidar` is known | |
| timing | all beams fire at the same instant; static scene | no motion distortion |

Why OS0 and not OS1: the OS1-128 has only ±22.5° vertical FOV, so from 2–3 m away at 1.5–2 m height it cannot see a
pallet on the floor. The ±45° OS0 can, but it still has a **blind cone below −45°**: with the LiDAR at height h above
the floor, nothing closer than roughly h horizontally is measured (≈ h − 0.14 m for the deck). The good-view camera
sampler keeps the pallets beyond that distance.

Consequences that are realistic and matter for the pipelines:
- **Ring spacing grows with range:** on the deck, neighbouring channels land ~8–20 cm apart at the distances used
  (columns are ~1–2 cm apart). The cloud is dense along each ring and sparse across rings.
- **Shadows:** surfaces behind boxes (seen from the LiDAR) get no points.
- **Parallax:** the LiDAR sees from 25 cm higher than the camera, so some LiDAR points are hidden from the camera and
  vice versa. Anything that matches pixels to LiDAR points must check camera visibility (see `camera_visible` and
  the visibility test in `lidar_backend/surface_ransac.py`).

---

## 4. How a point cloud is generated (`simulate_lidar` in `blender_common.py`)

The LiDAR is simulated by **ray casting against the exact scene geometry**: each beam is a ray, and its first hit is
one point. No laser physics.

1. **Collect the geometry.** After the scene is built, every mesh object is evaluated and its polygons are converted to
   world coordinates. All polygons go into one **BVH tree** (`mathutils.bvhtree.BVHTree.FromPolygons`). For each
   polygon we remember which object it came from (for labels).
2. **Beam directions.** Elevations `el = linspace(−45°, +45°, 128)`, azimuths `az = linspace(0, 2π, 1024, endpoint=False)`.
   Each (el, az) pair gives a unit vector in the LiDAR frame (x forward, y left, z up):
   `d = (cos el · cos az, cos el · sin az, sin el)`.
3. **Pose.** Sensor origin `L` = camera centre + (0, 0, 0.25) m. The directions are rotated to the world frame by the
   heading yaw: `d_world = Rz · d`.
4. **Ray cast.** For each of the 131,072 beams: `bvh.ray_cast(L, d_world, 40 m)` returns the nearest hit and its
   distance `r`. If nothing is hit within 40 m (e.g. beams going up over the walls), the beam gives **no point**.
5. **Noise.** The measured range is `r + N(0, σ²)` with σ = 1 cm, drawn from the scene's random generator, so a given
   seed reproduces the same cloud exactly.
6. **Output.** The point is `d · (r + noise)` in the **LiDAR frame**, plus the index of the object that was hit.

Result: about **86k–102k points per scene** (of 131,072 beams). To get world coordinates:
`P_world = P_lidar @ R.T + t` with `R, t` from `scene.json → lidar.T_world_lidar`.

### What is idealised
- Every surface returns: no dropouts from dark, shiny or grazing-angle surfaces, no intensity, no max-reflectivity
  limit, no multi-path.
- Infinitely thin beams: no beam divergence, so no "mixed pixels" smeared across box edges.
- Range noise only: no angular jitter, no outliers, no rain/dust.
- Perfectly uniform channel spacing and perfect extrinsic calibration between LiDAR and camera.
- One instantaneous scan of a static scene: no motion distortion, no rolling shutter.

### Labels (ground truth only)
`lidar_labels.npy[i]` indexes `scene.json → lidar.label_names`, the Blender object names, e.g. `p0_slat_3`,
`p1_box_2_0`, `p0_block_1_2`, `floor`, `wall_2`. They are used to score the pipelines and to build the oracle,
**never as input** to a pipeline.

---

## 5. Coverage control and difficulty (multi-pallet only)

The multi-pallet generator controls how well the LiDAR sees the free deck, as seen from the camera:

- For every **empty slot**, take the LiDAR points labelled as that pallet's deck slats that (a) project into the
  image and (b) are reachable by the camera ray (exact BVH ray check, 5 cm tolerance), i.e. LiDAR deck points the
  camera can also see.
- Split the slot (box footprint) into 3 × 3 sub-cells. **Coverage** = fraction of sub-cells containing at least one
  such point.
- A scene's score is its **worst** empty slot (`min_free_slot_coverage`).

Sampling procedure per scene: 4 of the 20 scene indices are drawn as *hard* in advance. For the others, up to 25 camera
poses are tried per layout and up to 20 layouts, until the worst coverage is ≥ **0.75** (`MIN_COV`).

| label | meaning | count in `blender_scenes/pallet_multi_scenes` |
|---|---|---|
| good | good-view sampler, worst empty-slot coverage ≥ 0.75 | 13 |
| partial | good-view sampler, target not reached after all retries (usually a far pallet hidden behind nearer boxes) | 3 (scenes 011, 013, 016) |
| hard | low oblique view, one camera, no coverage requirement | 4 (scenes 008, 009, 014, 019) |

The single-pallet generator has no coverage control (4 scenes, random viewpoints).

---

## 6. Output files

Per scene folder `scene_XXX/`:

| file | content |
|---|---|
| `rgb.png` | 960 × 720 Cycles render |
| `lidar.npy` | (N, 3) float32 points, **LiDAR frame** |
| `lidar_labels.npy` | (N,) int32 object index into `label_names` (ground truth only) |
| `scene.json` | layout(s), boxes, answers, camera K + `T_world_cam` (OpenCV), LiDAR `T_world_lidar` + settings + `label_names` |
| `preview.png` | image, image with camera-visible LiDAR projected, top-down ground truth |

Main `scene.json` fields:
- single-pallet: `pallet_length/width`, `cols/rows`, `box_size`, `spacing`, `margin`, `slots` (pallet-frame
  `center`, `filled`), `boxes`, `answer`, `deck_top_z`.
- multi-pallet: `pallets[]` (each with `id`, `center`, `yaw`, the layout fields, `slots` with `center` (pallet frame),
  `center_world`, `filled`, `lidar_coverage`, `boxes` in world coordinates with `yaw`, `answer`, `image_bbox`,
  `image_center`), `answer_total`, `difficulty`, `min_free_slot_coverage`, `deck_top_z`.

Scene folders hold only simulation data. Pipeline outputs (RoboPoint answers, SAM masks, backend figures and
grids, …) go to `results/<date_time>_<name>/<dataset>/<scene>/` (since 2026-11-21). The multi-pallet generation log
is `blender_scenes/pallet_multi_scenes/generation.log`.

---

## 7. Datasets and how to reproduce

| dataset | command (blender env, project root) | scenes | pallets / scene | points / scene |
|---|---|---|---|---|
| `blender_scenes/pallet_scenes/` | `python scene_sim/sim_pallet.py --n 4 --seed 0` | 4 | 1 | 85.5k–90.9k |
| `blender_scenes/pallet_multi_scenes/` | `python scene_sim/sim_pallet_multi.py --n 20 --seed 1 --n_hard 4` | 20 | 1 (×2), 2 (×8), 3 (×4), 4 (×6) | 86.6k–102.0k |
| `blender_scenes/warehouse_scenes/` | `python scene_sim/sim_warehouse.py --n 8 --seed 7` | 8 | 1 (×5), 2 (×3) | 131,072 (closed room) |
| `blender_scenes/zone_scenes/` | `python scene_sim/sim_zones.py --seed 11` (000); `--orders ACB BAC BCA CAB CBA --first 1 --seed 12 --slot_check` (001–005) | 6 | 3 (zones A/B/C) | 131,072 (closed room) |
| `blender_scenes/zone4_scenes/` | `python scene_sim/sim_zones.py --orders all4 --seed 21 --slot_check --out blender_scenes/zone4_scenes` (+ 2 re-runs, §9) | 24 | 4 (zones A–D, all orders) | 131,072 (closed room) |
| `blender_scenes/warehouse_marked_scenes/` | `python scene_sim/sim_warehouse.py --n 4 --seed 7 --markings --out blender_scenes/warehouse_marked_scenes` | 4 | = `blender_scenes/warehouse_scenes/scene_000–003` | identical to the pair |

Everything (layout, camera, LiDAR noise) is drawn from one `numpy` generator seeded by `--seed`, so a rerun reproduces
the same files. Checked on 2026-11-20 after moving the helpers into `blender_common.py`: regenerated `scene_000` of
both datasets gave byte-identical `lidar.npy` and `lidar_labels.npy`.

Other options: `--samples` (Cycles samples, 64), `--noise` (LiDAR range σ in m, 0.01), `--W/--H` (image size),
`--out`, and `--start k` (multi-pallet: skip scenes before k). Note that `--start` does **not** reproduce scene k of a
full run: the skipped scenes' layout/camera/noise draws are not consumed, so the random stream differs.

---

## 8. Warehouse scenes (`sim_warehouse.py`, added 2026-11-21)

Purpose: a more realistic, cluttered background for the front ends (SAM 3, pointing VLMs), with the pallets
themselves unchanged so every backend script and metric applies as is.

**Room:** closed, 14 × 11 m (walls at x = ±7, y = ±5.5 m), 6 m ceiling, darker concrete floor, grey walls,
12 rectangular ceiling light strips (2 × 0.4 m, 70 W) at 5.7 m. Lighting tuned once by eye (the first try at 260 W
was overexposed in the closed room).

**Racks** along the walls (each wall gets a rack row with probability 0.85):
- Steel racking: blue uprights (8 × 8 cm), orange beams (front + back, 12 cm tall), grey steel deck plates.
- Depth U(0.9, 1.1) m, height U(3.2, 4.6) m, bay width U(2.3, 2.8) m, 2+ bays per row, 15 cm from the wall; levels at the
  floor and then every U(0.95, 1.3) m starting at U(1.1, 1.5) m.
- Goods on every level, bay by bay: boxes 0.35–0.9 m wide, 0.35 m–(depth − 0.1) deep, 0.25–0.9 m tall, 10% empty
  gaps, 50% stacked two high when they fit. Materials: three cardboard shades, white boxes, blue / grey / black
  plastic totes. ~100–150 rack items per scene.
- A yellow painted floor lane 35 cm in front of each rack row.

**Labels:** 14 label images generated once per dataset with PIL (`blender_scenes/warehouse_scenes/_label_textures/`): 4×6 in
shipping labels (made-up company name, address, zone number, barcode, weight), SKU stickers with barcode, red
"FRAGILE" and "THIS SIDE UP" stickers. Mapped as image textures on thin planes 2 mm in front of a box face:
front faces of 60% of the rack boxes (cardboard / white), and 0–2 side faces of every pallet box. Printed sizes
9–15 cm, scaled down to fit small faces. Labels are separate objects (`*_boxlabel_*`), so they also show up in the
LiDAR labels (as box points).

**Pallets:** 1 or 2 (p = 0.4 / 0.6), same model and `place_pallets` as the multi-pallet scenes, in the middle of the
room. Not in the racks.

**Camera** (all scenes are "good" views; no hard set):
- Same height / distance rule as the multi-pallet good views, but the camera must be in the open floor area, at
  least 0.8 m from every rack front (`in_open_floor`).
- Pan U(−0.3, 0.3) rad, tilt biased upwards U(−0.3, 0.05) rad, so the pallets sit lower in the frame and the racks
  show behind them.
- Checks before simulating the LiDAR: pallets fully in frame (25 px margin); every empty-slot corner above −43°
  from the LiDAR (inside the ±45° field of view with 2° margin, `slots_in_lidar_fov`); racks / rack goods cover
  ≥ 15% of a 40 × 30 ray grid over the image (`rack_fraction`).
- Then LiDAR coverage as in section 5: worst empty slot ≥ 0.75, up to 25 cameras × 20 layouts. A scene that never
  reaches it is saved with `difficulty = "warehouse_partial"`.

**Extra `scene.json` fields:** `shelves[]` (wall, along-wall span, depth, height, bays, level heights, front offset),
`n_shelf_items`, `n_labels`, `rack_image_fraction`, `room`; `difficulty` = "warehouse". LiDAR points: all 131,072
beams hit something (closed room).

**Not modelled:** pallets on the racks, forklifts / people, wrapped pallets, damaged boxes, dust; labels are flat
decals (no curl).

Reproduce: `python scene_sim/sim_warehouse.py --n 8 --seed 7` (blender env, project root; Cycles 96 samples).

### 8.1 Floor markings (`--markings`, `floor_markings.py`, added 2026-11-22)

Purpose: more image clutter on the floor around the pallets, in particular **pallet-shaped distractors** (empty bay
outlines) for "pallet" prompts and pointing models.

Painted into one top-down floor texture (5 mm texels over the 15 × 12 m floor slab), mixed into the concrete material
by an alpha map (paint slightly glossier: roughness 0.8 → 0.5). Colours follow common floor-marking practice:
- **Pallet bays:** one style per scene, outline (55%) or corner marks (45%), white / yellow / blue / green, 5–7.5 cm
  lines, 8–18 cm margin around each pallet; 80% get a stencilled bay ID (e.g. `D-31`). Plus **1–3 empty bays**
  (1.2 × 1.0 or 1.2 × 0.8 m pallet footprints): 60% in a row next to an existing bay, else 1.5–4 m from the pallets.
- **Forklift route** (80%): two yellow 10 cm lines 2.6–3.6 m apart across the open floor (stopping short of racks and
  bays), 2–4 white direction arrows; 50% a STOP bar + "STOP"; 60% a white zebra crossing.
- **Hazard zones:** yellow/black hatching at rack ends (50% per end); 1–2 red/white or yellow/black keep-clear zones
  against a wall with "KEEP CLEAR".
- **Words:** 1–3 of NO STORAGE, KEEP CLEAR, FORKLIFT ROUTE, SLOW, LOADING ZONE, NO PARKING, STAGING AREA.
- **Wear:** saw-cut joints every 4–6 m, 8–19 tyre marks (arcs, 10–27% opacity), 3–8 stains, patchy worn paint.

Markings avoid each other, the racks and the pallets (a coarse 5 cm occupancy mask). **They add no geometry and use
their own random generator** (`[seed, 1000 + scene, attempt]`), so with the same `--seed` the layout, camera, LiDAR
scan and labels are byte-identical to the unmarked run: `blender_scenes/warehouse_marked_scenes/scene_k` is a matched pair of
`blender_scenes/warehouse_scenes/scene_k`, differing only in the image. scene.json gets `floor_markings` (items with kind, colour,
centre, size, yaw); the texture is saved as `floor_markings_rgb.png` / `floor_markings_alpha.png` in the scene folder.

Reproduce: `python scene_sim/sim_warehouse.py --n 4 --seed 7 --markings --out blender_scenes/warehouse_marked_scenes`.

---

## 9. Zone scene (`sim_zones.py`, added 2026-11-22)

Purpose: zone-specific questions ("how many more boxes fit on the pallet in zone B?"), so the model has to ground a
text reference (a wall sign) before measuring.

- Same closed room, lights and concrete floor as the warehouse scenes; **no racks, no floor markings**.
- **Three pallets in a row against the wall at y = +5.5 m** (yaw 0, length along the wall, back edge 25 cm from the
  wall, 0.4–0.7 m apart, length ≤ 1.4 m). Pallet ids 0, 1, 2 = zones A, B, C, left to right in the image.
  **The three answers are all different**, so a wrong zone gives a wrong number.
- **Signs:** identical yellow boards 0.9 × 0.45 m with black "ZONE A/B/C" (only the letter differs), centred above each
  pallet at 1.6–1.9 m, 3 mm in front of the wall; objects `wall_sign_zone_X` (count as wall in point-kind diagnostics;
  the LiDAR hits them).
- **Camera:** facing the wall from 3.8–6 m, height 1.5–2.2 m; all pallets and signs in frame (25 px margin); empty
  slots inside the LiDAR field of view; worst empty-slot coverage ≥ 0.75 (up to 15 cameras × 20 layouts).
- `scene.json`: multi-pallet format + per-pallet `zone`, `zones[]` (zone, pallet id, sign centre / size / image box),
  `answers_by_zone`; `difficulty` = "zones".

| scene | answers by zone | worst slot coverage | attempts |
|---|---|---|---|
| 000 | A: 2, B: 5, C: 4 | 0.78 | 7 (45 s) |
| 001–005 | see below | 0.78 each | 0–3 |

**Permuted sign orders (2026-11-22).** `--orders` sets the sign letters left to right, one scene per order, so a model
that assumes "A, B, C = left, middle, right" fails. Scenes 001–005 use every non-alphabetical order:
`python scene_sim/sim_zones.py --orders ACB BAC BCA CAB CBA --first 1 --seed 12 --slot_check` (49 s).
`--slot_check` (added after scene_000; a first batch without it failed the coverage test on 3/5 scenes, because a
camera facing the pallets cannot see an empty back-row slot behind a front-row box):
- **layouts are loaded from the wall side forward** (`front_open`: no empty slot has a box in front of it in the
  same column) — a dataset assumption, stated so it is not mistaken for a general property;
- cameras must see ≥ 7/9 sub-cell centres of every empty slot (ray cast) before the LiDAR is simulated.
`scene.json` gets `sign_order`. Overview: `blender_scenes/zone_scenes/overview.png`.

| scene | signs (left → right) | free slots A / B / C |
|---|---|---|
| 000 | A B C | 2 / 5 / 4 |
| 001 | A C B | 2 / 4 / 3 |
| 002 | B A C | 1 / 8 / 5 |
| 003 | B C A | 3 / 1 / 5 |
| 004 | C A B | 11 / 3 / 4 |
| 005 | C B A | 2 / 3 / 5 |

**Four zones (2026-11-22): `blender_scenes/zone4_scenes/`, all 24 orders of A B C D.** `python scene_sim/sim_zones.py --orders all4
--seed 21 --slot_check --out blender_scenes/zone4_scenes` (19 min); scenes 019 (DACB) and 022 (DCAB) stayed below coverage 0.75
after 20 layouts and were regenerated alone with `--orders DACB --first 19 --seed 2119` and `--orders DCAB --first 22
--seed 2122` (commands in `blender_scenes/zone4_scenes/generation.log`). Four-zone settings (`CFG[4]`; three-zone scenes unchanged,
checked: regenerated blender_scenes/zone_scenes/scene_001 has a byte-identical lidar.npy): pallets ≤ 1.2 m, 0.3–0.5 m apart,
signs 0.75 × 0.375 m, camera 4.5–7.5 m from the wall. Every letter is at every position exactly 6 times; the four
answers differ in every scene; all 24 scenes "zones" (worst empty-slot coverage 0.78). Overview:
`blender_scenes/zone4_scenes/overview.png`.
Measured: sign width in image 100-162 px (median 126); camera 4.8-5.8 m from the wall; letters ≈ 20 px tall (smaller than in the three-zone scenes).

| scene | signs (left → right) | free slots A / B / C / D |
|---|---|---|
| 000 | A B C D | 5 / 3 / 2 / 1 |
| 001 | A B D C | 1 / 5 / 3 / 2 |
| 002 | A C B D | 2 / 3 / 5 / 1 |
| 003 | A C D B | 3 / 2 / 1 / 5 |
| 004 | A D B C | 1 / 5 / 3 / 2 |
| 005 | A D C B | 1 / 2 / 5 / 3 |
| 006 | B A C D | 2 / 1 / 3 / 4 |
| 007 | B A D C | 2 / 1 / 3 / 4 |
| 008 | B C A D | 8 / 3 / 5 / 2 |
| 009 | B C D A | 1 / 3 / 2 / 4 |
| 010 | B D A C | 2 / 3 / 1 / 5 |
| 011 | B D C A | 5 / 2 / 3 / 1 |
| 012 | C A B D | 2 / 1 / 5 / 4 |
| 013 | C A D B | 2 / 5 / 1 / 3 |
| 014 | C B A D | 3 / 5 / 1 / 2 |
| 015 | C B D A | 1 / 2 / 4 / 3 |
| 016 | C D A B | 5 / 3 / 1 / 2 |
| 017 | C D B A | 3 / 1 / 2 / 4 |
| 018 | D A B C | 3 / 4 / 5 / 2 |
| 019 | D A C B | 3 / 1 / 2 / 4 |
| 020 | D B A C | 3 / 1 / 4 / 5 |
| 021 | D B C A | 3 / 1 / 5 / 2 |
| 022 | D C A B | 1 / 4 / 2 / 3 |
| 023 | D C B A | 3 / 4 / 2 / 1 |

---

## 10. Isaac Sim shelf scenes (`isaac_sim/sim_shelf_scenes.py`, added 2026-11-23)

Purpose: *"how many more boxes of the same size fit on the shelf?"* for pallets standing **on a pallet rack**,
seen by a ground robot. This is the first dataset built in **NVIDIA Isaac Sim 6.2** (RTX rendering, RTX LiDAR), not
Blender. Run in `isaac_sim/env` (see `isaac_sim/README.md`):
`cd isaac_sim && env/bin/python sim_shelf_scenes.py --n 8 --seed 0` → `isaac_sim_scenes/shelf_scenes/` (about 20 s per scene, one process each).

**Scene**
- Room: NVIDIA `Simple_Warehouse/warehouse.usd` (24 × 36 m hall, ceiling lamps, brick/metal walls, floor markings),
  with its own racks, pallets, boxes, KLT bins, signs, extinguishers and push cart switched off.
- **Rack** against the wall at x ≈ −10 (back 25 cm from the wall), made from the Isaac rack kit:
  - 3 m `SM_RackFrame_03` uprights (stacked to 6 m);
  - 4 m `SM_RackShelf_01` beam levels with tops at 1.40 / 2.80 / 4.20 m;
  - **3 bays × 3 pallet levels** (floor, 1.40, 2.80; the 4.20 level is only the cap) × **3 pallet positions** per
    bay level, so 27 positions;
  - the middle bay is the **target bay**: 9 positions, all in camera view.
  - Rack centre along the wall ∈ U(−1, 7) m.
- **Pallets:** `SM_PaletteA_01`, 1.21 m along the face × 1.0 m deep × 0.21 m, front 2 cm behind the beam face, ±3 cm
  jitter along the face.
- **Boxes:** one size per scene, from a cardboard-box mesh (`SM_CardBoxA/B/C`) scaled to:
  - w (along the face) ∈ U(0.25, 0.60), d (depth) ∈ U(0.25, 0.50), h ∈ U(0.18, 0.40) m;
  - gap ∈ U(1, 2.5) cm, ±5 mm jitter;
  - grid nx × ny × nz with nx = ⌊(1.213 + gap)/(w + gap)⌋, ny likewise for depth, nz = ⌊0.739/h⌋. Here 0.739 m is
    the clearance under the beam above (0.819 m) minus 8 cm. Every level has the same clearance.
  - The size is resampled until nx, ny, nz ≥ 2. The 8 scenes have grids from 2×2×2 to 4×2×2 and 2×3×3
    (capacity 8–18 per pallet).
- **Fill state per position:** no_pallet 0.10 / empty 0.25 / partial 0.40 / full 0.25. The target bay is resampled
  until it has at least one empty, one partial and one full pallet.
  - Partial: k ~ U{1, cap−1} boxes added one at a time on a random column that is not full yet, so every box is
    supported. Back-row boxes in front of empty front slots, and tall front stacks hiding the back, both occur.
- **Ground truth:**
  - per pallet: `free = nx·ny·nz − n_boxes` (boxes stay on the grid; no rotated packing);
  - no_pallet positions count 0;
  - `answer_target_bay` = sum over the 9 target positions, also given per level (`answer_target_per_level`).

**Robot and sensors**
- NVIDIA **Nova Carter** with a mast, facing the target bay **squarely** (heading perpendicular to the rack face):
  - LiDAR-to-rack-face distance ∈ U(3.2, 4.2) m;
  - sideways offset from the bay centre ∈ U(−0.25, 0.25) m.
- **Camera:** 1.0 m high, 5 cm ahead of the base origin, pitched **up 12°** so all three levels fit. Pinhole,
  **90° HFOV, 1280 × 960**, fx = fy = 640, principal point at the centre. RTX rendering. `depth.npy` = distance to
  the image plane (m).
- **LiDAR:** Isaac **RTX LiDAR, Ouster OS0 REV7 128 ch, 10 Hz, 1024 columns** (vendor model: ±45° vertical FOV).
  - Mounted **25 cm directly above the camera**, level, heading = robot heading (the same convention as section 3).
  - One full accumulated scan, about **120.6k points**.
  - Returns come from the RTX sensor model (with its own noise and material response), not an exact ray cast.
  - Points are in the LiDAR frame (x forward, y left, z up). Self-hits on the robot are removed.
- **Labels:** each LiDAR return's object ID is resolved to a prim path with the `StableIdMap` annotator, then mapped to:
  - our names (`pallet_b1_l2_s0`, `box_b1_l2_s0_<ix>_<iy>_<iz>`, `shelf_b1_2`, `frame_3`);
  - or `env/<top-level prim>` for the warehouse.
  Ground truth only.

**"In good view" checks** (stored per target position):
- `lidar_opening_coverage`: the position's front opening (pallet width × floor/shelf top up to the beam above) is
  split into 4 × 3 cells. Coverage = the fraction of cells crossed by at least one LiDAR beam that ends at or behind
  the rack face. **1.00 for all 72 target positions.**
- `opening_in_image`: all four opening corners project inside the image with a 10 px margin. **True for all.**
- `lidar_points`: returns on that pallet and its boxes (about 230–800 per target position).

**Numbering:** bays, slots and box columns (`ix`) increase **left → right as seen from the aisle** / in the image.
`iy = 0` is the front row and `iz = 0` the bottom layer. The rack frame in `scene.json → rack.T_world_rack` has
x along the face pointing to the *left* as seen from the aisle, y out toward the aisle, and z up.

**Output** (`isaac_sim_scenes/shelf_scenes/scene_XXX/`):
- `rgb.png`, `depth.npy`, `lidar.npy`, `lidar_labels.npy`;
- `scene.json`: box size and grid; `positions[]` with state, occupancy `[iz][iy][ix]`, pallet top-centre and box
  centres in world coordinates, capacity / n_boxes / free, coverage; camera `K` + `T_world_cam` (OpenCV); LiDAR
  `T_world_lidar` + `label_names`; robot pose; rack geometry;
- `overview.png`: third-person view with the robot;
- `preview.png`: image, LiDAR projected, overview, ground-truth grid.

`isaac_sim_scenes/shelf_scenes/overview.png` shows all 8 camera images; `generation.log` gives one line per scene.

**Things to know**
- **Top level is above the sensors** (deck at 3.01 m, LiDAR at 1.25 m). Both see it from below: boxes in the back
  row show only as a thin strip over the pallet edge (e.g. scene_002, b1_l2_s2: 4 back-row boxes).
- Partial pallets can hide boxes behind a full front column. The answer is defined by the true occupancy, so some
  scenes cannot be counted exactly from this one viewpoint.
- Generation runs one process per scene because the StableIdMap does not pick up prims created after the first
  scan. Scene i uses seed `[seed, i]`, so `--scene i` regenerates a single scene (identical layout, ground truth and poses; LiDAR
  returns and pixels differ slightly from RTX noise, e.g. 120601 vs 120612 points).

---

## 11. Isaac Sim ports of the Blender pallet scenes (added 2026-11-23)

The plan is to port every pallet-only Blender dataset to Isaac Sim, one at a time, each checked by the user before
the next. Each port **rebuilds the scene from the Blender `scene.json`**: same geometry, object names, box centres
(jitter included), camera K and `T_world_cam`, and LiDAR `T_world_lidar`. The ground truth (`answer`, slots, boxes)
is therefore identical, and results can be compared Blender vs Isaac scene by scene. One process per scene (see
§10).

### 11.1 Single-pallet scenes: `isaac_sim/sim_pallet.py` → `isaac_sim_scenes/isaac_pallet_scenes/` (4 scenes)
`cd isaac_sim && env/bin/python sim_pallet.py` (about 12 s per scene; `--scene i` for one).

What changes:
- **Rendering:** Isaac RTX (real-time ray tracing) instead of Cycles.
- **Materials:** flat `UsdPreviewSurface` colours, set to the mean of Blender's two noise colours. No noise texture.
- **Lights** (USD units, tuned so that mean image brightness matches Blender: 170 vs 165 on scene_000):
  - three 2 × 2 m `RectLight`s at 4.5 m, intensity 6000;
  - `DistantLight` sun, intensity 150, angle 5°, same direction (40°, 15°);
  - `DomeLight` ambient, intensity 150 (replaces the dark world colour).
- **LiDAR:** Isaac RTX **Ouster OS0 REV7 128 ch × 1024** at exactly the Blender `T_world_lidar` (asserted to
  1e-4). It replaces the ideal ray cast with 1 cm Gaussian noise: the vendor beam pattern and the RTX return /
  noise model are used. Labels are the same object names (`floor`, `wall_0`, `pallet_slat_3`, `box_1_2`,
  `tape_1_2`, …).
- **New file:** `depth.npy` (camera distance to the image plane, m). `preview.png` uses it for the camera-visibility
  test (point within 3 cm of the depth image) instead of `camera_visible`.

Checks (scene_000 unless stated):
- Ground-truth box corners projected with the shared K / `T_world_cam` land on the box corners in both renders.
- LiDAR points per scene, Blender → Isaac: 85546 → 84976, 87899 → 87314, 90883 → 90095, 87845 → 87239 (−0.7 %).
- Per-class counts on scene_000, Blender → Isaac: floor 41944 → 41690, wall 42108 → 41895, pallet 596 → 552,
  box 798 → 750, tape 100 → 93.
- Floor points' z spread: Blender 5.0 mm (its 1 cm noise along slanted beams), Isaac 2.6 mm.
- Mean absolute pixel difference to Blender: 10–12 grey levels. The rest is shading and texture.

`isaac_sim_scenes/isaac_pallet_scenes/comparison.png`: Blender (left) vs Isaac (right) for all 4 scenes.

---

## 12. Warehouse shelf scenes from NVIDIA's warehouse (added 2026-11-23)

`isaac_sim/sim_warehouse_shelves.py` → `isaac_sim_scenes/warehouse_shelf_scenes/` (8 scenes, `--n 8 --seed 0`, ~3 min).
Unlike §10, which builds its own rack, this uses NVIDIA's `Simple_Warehouse/warehouse_multiple_shelves.usd` **as
authored**: realistic racks with mixed goods (pallets, card boxes, plastic crates, pallets of KLT bins).

**Environment:** 3 rack rows (`/Root/Shelf_0..2`) along world y, each 4 bays × 4 m between uprights, 1.08 m deep.
Shelf tops (where goods sit) at 1.30 / 2.80 / 4.10 m, plus a top shelf at 5.96 m in some bays. Shelves are 16 cm
deep at mid-span. Their bounding box is 37 cm deep, because end connectors hang 19 cm below the beams, so beam top and
underside are measured from the mesh over the middle 80 % of the span. Open faces with ≥ 4.5 m of aisle: Shelf_0 +x,
Shelf_1 −x and +x, Shelf_2 −x, so 16 target bays. Shelf_0 −x and Shelf_2 +x stand against walls.

**Per scene:**
1. **Clean-up:** the source scene has bins resting on nothing (bin sets with gaps in a column); 15 such goods are
   removed first, repeatedly, until all goods rest on the floor, a shelf or other goods.
2. **Thinning:** goods (pallet / box / crate / bin) are visited in random order. Each is removed with probability
   `--p_remove` (0.3) if nothing rests on it, giving 63–88 removals per scene.
3. **Target:** the i-th bay of a seeded shuffle of the 16.
4. **Robot:** the §10 robot (Nova Carter, camera 1.0 m / 90° / 1280×960 / pitch +12°, OS0-128 at 1.25 m) faces the
   bay squarely from 3.0–4.0 m (LiDAR to the face), lateral ±0.3 m.

**Ground truth** (`scene.json`):
- `objects`: every asset instance in the racks (~660). Each has category (rack_upright, rack_beam, rack_guard,
  pallet, box, crate, bin, sign, floor_decal, fire_extinguisher), asset, row, oriented 3D box (`center`, `size`,
  `R`), world AABB, `in_target_bay`, shelf `level` (goods), `lidar_points` and `image_pixels`.
- `target`: row, face, bay, face plane x, bay y-range / width, rack depth. Per level: `support_z`,
  `clearance_top_z` (underside of the next shelf), `clear_height`, and the goods on that level.
- `racks`: the same bay / shelf geometry for all rows. `removed_goods`, `removed_floating_in_source`.
- `label_names`, indexed by `lidar_labels.npy` and `instance.npy`. Building parts are `env/<prim>`.

**Checks** (`isaac_sim/validate_warehouse_shelves.py` → `validation.txt`, all 8 scenes):
- LiDAR floor at z = 0.0 ± 0.2 cm.
- For every object hit by ≥ 5 points (198–345 per scene), 99 % of its points lie within 0.4–0.7 cm (median) and at
  most 4.1 cm of its own ground-truth box.
- No goods rest on nothing.
- LiDAR labels agree with the image instance mask at 99.2–99.6 % of camera-visible points.
- GT boxes projected into the image land on the goods and beams (`preview.png`, top left).

| scene | target | LiDAR–face (m) | goods per level (floor, 1, 2, 3, …) | LiDAR pts on target-bay goods |
|---|---|---|---|---|
| 000 | Shelf_0 +x bay 2 | 3.41 | 1, 5, 2, 0, 0 | 2105 |
| 001 | Shelf_1 −x bay 3 | 3.32 | 66, 3, 1, 0 | 3247 |
| 002 | Shelf_0 +x bay 3 | 3.99 | 60, 20, 2, 0 | 2848 |
| 003 | Shelf_1 −x bay 2 | 3.45 | 31, 5, 3, 0, 0 | 2881 |
| 004 | Shelf_0 +x bay 0 | 3.98 | 0, 1, 9, 5 | 1941 |
| 005 | Shelf_1 +x bay 0 | 3.89 | 1, 5, 8, 4 | 2188 |
| 006 | Shelf_1 +x bay 3 | 3.17 | 71, 3, 1, 0 | 3717 |
| 007 | Shelf_1 +x bay 1 | 3.90 | 1, 3, 2, 9 | 2080 |

Goods are counted per object, so a pallet of bins counts as 1 pallet + its bins. Mixed goods sizes mean there is no
single "boxes that fit" answer here as in §10: the ground truth is geometric (free volume = level space minus the
goods boxes).

**LiDAR fix (all Isaac scripts, 2026-11-23):** the RTX output contains 0–5 zero-range returns per scan at the sensor
origin, with arbitrary labels. Returns with range < 0.5 m (OS0 minimum range) are now dropped. They were removed from
the existing `shelf_scenes` and `isaac_pallet_scenes` files (all were labelled as walls, so per-pallet counts and
answers are unchanged; `scene.json` → `lidar.note_2026_11_23`).

### 12.1 Slot-labelled version: `--slot_signs` → `isaac_sim_scenes/warehouse_slot_scenes/` (8 scenes)

`cd isaac_sim && env/bin/python sim_warehouse_shelves.py --n 8 --seed 0 --slot_signs` (~2 min). Each scene is the
§12 scene with the same seed (same goods, removals, robot and camera poses; checked equal in scene.json) plus signs,
so the two datasets are matched pairs.

**Slots and signs**
- A slot is one bay (between upright centres) × one level (from `support_z` up to the underside of the next beam).
  51 slots per scene, on the faces with an aisle: Shelf_0 +x, Shelf_1 both faces (one physical slot, same number on
  both), Shelf_2 −x.
- Sign: a 0.44 × 0.18 m white plate with a black border, an arrow and a bold 2-digit number. Numbers are random and
  distinct per scene (10–99; own random stream `[seed, i, 7]`), so the answer needs the sign to be read.
- "▲ NN" sits on the front of the beam the slot's goods rest on. Floor slots have no such beam, so their "▼ NN" plate
  hangs just under the first beam. Signs sit 6 mm in front of the beam face. They are part of the LiDAR and
  instance labels (`SlotSigns/slot_NN_px|mx`, category `slot_sign`).

**Answer** ("How many more pallets can fit into shelf slot NN?"):
- Free length along the face = usable width `[y0 + 6.35 cm, y1 − 6.35 cm]` (3.87 m) minus the y-extent of every goods
  object resting in the slot.
- `pallets_fit_more` = Σ over free intervals of ⌊(L − 0.05) / (W + 0.05)⌋, with W the short side of the scene's
  standard pallet (`pallet_spec`): NVIDIA `SM_PaletteA_01`, measured at 1.2132 × 1.0029 × 0.2111 m. It is the most
  common pallet in every scene (33–38 of 39–45 pallet instances); the others are a scaled-up copy
  (1.259 × 1.059 m) and `SM_PaletteA_02` (1.248 × 0.854 m). Positions are 1.003 m wide (long side into the
  1.08 m-deep rack) with 5 cm clearance; empty slot = 3; height never limits. **Superseded the same day by per-slot
  orientation (below).** Until 2026-11-23 a nominal 1.0 m width
  was used; switching to the exact size changed 1 of 408 slot answers (scene_001 slot 16: 2 → 1, a 2.155 m gap vs
  2.156 m needed; not a question) and no question answer or ambiguity flag.
- **Per-slot pallet orientation** (`slots[].pallet_orientation`, set by `make_slot_questions.py`): new pallets go in
  the way the pallets already in the slot stand (majority). If the slot holds no pallet, or a tie, the majority of
  the pallets in that rack row in the scene is used: long side along the shelf in every row (264 along vs 72 into,
  over all scenes). W along the shelf = 1.2132 m ("along") or 1.0029 m ("into"). The question states the orientation.
  Effect: an empty bay holds 3 pallets "along" with only 3.3 cm to spare (3 × 1.2132 + 4 × 0.05 = 3.840 vs 3.873 m),
  so every empty-slot question becomes ambiguous.
- `answer_margin_m`: how much a free length could change before the answer changes. `ambiguous` = margin < 10 cm.
  Example: scene_004 slot 73 leaves 1.096 m where 1.106 m is needed.
- `sign_in_view.readable` = the sign on the robot's face is fully in the image, ≥ 60 % unoccluded (instance mask vs
  projected area) and ≥ 400 px.

**Result:** 38 readable slots over 8 scenes (4–6 per scene, levels 0–3), 3 of them ambiguous. The 35 unambiguous
answers: 0 × 15, 1 × 8, 2 × 5, 3 × 7. Validation as in §12 (`validation.txt`): no floating goods, labelled points
≤ 4.0 cm outside their box, LiDAR/image labels agree on 99.2–99.6 %. `preview.png` (top left) prints "NN: +k" (and
"?" if ambiguous) at each readable sign. Checked by eye on scenes 000, 004, 007.

**Gotcha:** the sign textures first rendered black. On a stage opened from NVIDIA's server, a bare absolute texture
path is resolved against the https server, and the texture fails silently. A `file://` URL fixes it.

#### 12.1.1 Questions and answers (`isaac_sim/make_slot_questions.py`)

`python3 isaac_sim/make_slot_questions.py isaac_sim_scenes/warehouse_slot_scenes` writes `questions.jsonl` (all), per
scene `questions.json` + `questions_review.png`, and `questions_review.md` (one table per scene, for review). There are
84 questions:

| type | n | question | answer |
|---|---|---|---|
| count | 38 | "How many more pallets measuring 1.213 m x 1.003 m (and 0.211 m tall) can fit into shelf slot NN?" (rule spelled out: 1.213 m side into the rack, so 1.003 m of shelf each; 5 cm clearance; integer or "cannot tell") | `pallets_fit_more` |
| locate | 38 | "Point to shelf slot NN" (pixel x, y or "cannot tell") | a point inside `slot_polygon_px` (the slot's front opening) |
| not_visible | 8 | count question about a real slot whose sign has no visible pixel | "cannot tell" |

- **Main set** = count questions that are not ambiguous (margin ≥ 10 cm) and not partly out of view (≥ 98 % of the
  slot's length in the image at goods height, 5–45 cm above the support). With per-slot orientation: 19 questions,
  answers 0 × 11, 1 × 8 (it was 29 with 0 × 11, 1 × 7, 2 × 5, 3 × 6 under "long side into the rack" for every slot).
- Excluded: 13 ambiguous (all 7 empty slots, 3 pallets "along" fit by 3.3 cm; 6 slots with pallets "along" whose 1-
  or 2-pallet answer hangs on 1.2–5.2 cm) and 6 partly out of view (neighbour-bay slots cut by the image edge).
- Each count question carries the free gaps left → right as seen by the robot, the goods in the slot, the margin, and
  a `measurement_hint` sentence giving the free gaps (for the "measurements given" condition).
- The pallet size in the question is the scene's own standard pallet, measured from its geometry; the script also
  writes the recomputed answers back into each `scene.json` (`pallet_spec`, `slots[]`, `readable_slots`).
- The review images outline every slot in the camera image and draw a bar per slot: goods grey, pallets that still
  fit green, gap widths above.

---

## 13. Rack slot scenes with designed clearances: `isaac_sim/sim_slot_racks.py` → `isaac_sim_scenes/rack_slot_scenes/` (added 2026-11-23)

**Why:** in NVIDIA's warehouse the bays are 3.873 m wide whatever the pallets. Three pallets long side along fit by
3.3 cm, so many "how many more fit" answers hinged on centimetres (§12.1.1). The paper's claim is that VLMs get the
semantics but not the metric sizes. The answers must therefore be robust to small measurement errors, so that
errors come from the model and not from the ground truth. The metric sizes must also be measured directly.

**Design** (user's rule: when pallets fit, 10–15 cm free on each side):
- **Room and rack:** NVIDIA's `Simple_Warehouse/warehouse.usd` room with its own racks and props off. Our rack runs
  along the west wall, facing +x, built from the Isaac rack kit (`SM_RackFrame_03` uprights; `SM_RackShelf_01`
  shelves scaled to the bay length). 3 bays × 3 levels (floor, 1.35 m, 2.75 m; a 4.15 m shelf caps the top).
- **Pallet:** `SM_PaletteA_01`, 1.2132 × 1.0029 × 0.2111 m.
- **Bays:** each is built for one orientation and K = 2 or 3 pallets. Usable width = K × w + (K + 1) × g0 with
  g0 ∈ [0.105, 0.15] m; w = 1.2132 m (long side along) or 1.0029 m (long side into the rack). Bays measure
  2.3–4.2 m usable (2.45–4.37 m between upright centres), so "3 per bay" is no longer a valid prior.
- **Slots:** the answer k ∈ 0..K is drawn uniformly, then a layout is planned:
  - free stretches holding n ≥ 1 pallets, each n × w + (n + 1) × g with g ∈ [0.105, 0.15];
  - goods: pallets of the bay's orientation, 70 % loaded with boxes; bare box stacks 0.4–1.3 m wide;
  - small gaps between goods of 3 cm to min(0.6, w − 0.05) m, which never fit a pallet.

  With the question's 5 cm clearance every answer has a margin ≥ 0.11 m. After building, the free intervals are
  recomputed from the objects' bounding boxes, and the answer and margin are asserted against the plan.
- **Signs, robot, sensors, outputs:** same as §12.1 (signs "▲ NN" / "▼ NN"; Nova Carter 3–4 m from the middle bay;
  camera 1.0 m, 90°, 1280 × 960; OS0-128). Same scene.json schema, plus `design`, `slots[].plan` and
  `slots[].pallet_orientation_designed`. `make_slot_questions.py` works on it unchanged.

**Questions** (`make_slot_questions.py`, which now uses the designed orientation and adds the metric questions):

| type | n | main set | answer |
|---|---|---|---|
| count | 100 | 52 (0 × 18, 1 × 13, 2 × 16, 3 × 5) | pallets that still fit; 0 ambiguous; min margin 0.111 m |
| locate | 100 | — | point inside the slot opening |
| measure_width | 100 | 52 | clear distance between the slot's upright faces, 2.32–4.21 m |
| measure_gap | 100 | 52 | longest empty stretch along the shelf, 0.13–4.21 m |
| not_visible | 5 | — | "cannot tell" |

The 48 count questions outside the main set are all neighbour-bay slots cut by the image edge (52–95 % of their width
in view). The main set is 48 target-bay + 4 neighbour slots.

**Checks:**
- Planner test: 300 random scenes, every slot's answer as planned, min margin 0.110 m.
- All 16 built scenes passed the plan check.
- `validation.txt`: 0 floating goods; labelled LiDAR points ≤ 1.5 cm outside their box; LiDAR/image labels agree
  99.3–99.6 %.
- Review images checked by eye on scene_000 and scene_007.

`openai_slot_eval.py` now also scores the metric questions: relative error, "correct" if ≤ 10 %, plus the mean
relative error per type in `summary.json`.

### 13.1 Standard US rack sizes → `isaac_sim_scenes/rack_slot_scenes_us/` (2026-11-24)

The bays above have odd widths (91–167 in) and a 42.4 in depth (the asset's native 1.076 m). `sim_slot_racks.py` now
uses standard US selective-rack sizes. `rack_slot_scenes/` is kept as it was.
- **Frames:** 42 in (1.0668 m) deep. `SM_RackShelf_01` and `SM_RackFrame_03` are scaled in depth to match.
- **Bays** (`BAY_TYPES`, drawn uniformly; beam length = clear width between upright faces):

  | beam | pallets | side gap when empty | empty-slot margin |
  |---|---|---|---|
  | 96 in (2.438 m) | 2, long side into the rack | 14.4 cm | 0.283 m |
  | 108 in (2.743 m) | 2, long side along the beam | 10.6 cm | 0.167 m |
  | 120 in (3.048 m) | 2, long side along the beam | 20.7 cm | 0.472 m |
  | 144 in (3.658 m) | 3, long side into the rack | 16.2 cm | 0.449 m |

  3 pallets long side along would need 156–168 in beams (not standard), so that bay type is dropped.
- **Pallet:** unchanged (47.8 × 39.5 in, ~GMA 48 × 40). "Into" pallets overhang the 42 in frame by 2.9 in front
  and back, as 48 in deep pallets do on real 42 in frames.
- **Slots:** planning unchanged (free stretches with 10.5–15 cm per side).
- **Planner test:** 400 random scenes (1200 bays), every answer as planned, min margin 0.110 m.
- `scene.json` → `racks.Rack.frame_depth_in` and `bays[].beam_length_in`.

## 14. NFPA-13 code-compliant rack scenes (pilot): `isaac_sim/sim_code_racks.py` + `isaac_sim/warehouse_protocol.py` → `isaac_sim_scenes/code_rack_pilot/` (added 2026-11-24)

Implements `isaac_sim/procedural_warehouse_dataset_protocol.pdf` (phases 1, 2, 4 tasks 1–3, 5), pilot scale (6 scenes).
`warehouse_protocol.py` is plain Python (catalog, layouts, traps, audit, legality checker, queries) and has a self test:
`python3 isaac_sim/warehouse_protocol.py --selftest 300` (plans 300 scenes, audits ~100k rule checks, asserts the trap answers).

**Decisions (user, 2026-11-24):** 120"x42" "3 narrow" option dropped (infeasible); exactly-6 in cases kept (Trap C, 108x48 bays
with 48x48 pallets); legal/illegal uses a tolerance.

**Tolerance policy:** NFPA 13 gives flues as *nominal* 6 in. (150 mm) and permits random variations in their width, so:
legal iff value >= nominal − 1/4 in (6.35 mm) — flue >= 146.05 mm, upright clearance >= 69.85 mm, sprinkler clearance
>= 450.85 / 907.65 mm (the sprinkler rule is a hard minimum in NFPA 13; the same 1/4 in is applied as measurement tolerance).
No query is generated within ±3 mm of a threshold; physical fit = >= 2 cm clearance, collision = >= 2 cm penetration
(protocol), in between not used. A designed exact-6 in flue is 6.35 mm above the threshold → legal, stable.

**Scene:** own building (ceiling 20/24/28/32 ft, red sprinkler branch lines on a 3.05 m grid, standard spray 18 in / ESFR
36 in clearance), aisle 2.9–3.6 m along x, two back-to-back double-row runs (A on +y, B on −y; front rows face the aisle).
Racks from boxes: 3 in uprights with bracing, front/rear step beams (4–5 in on 96–108 in spans, 5–6 in on 120–144 in),
wire decks; deck elevations Z_k = Z_{k-1} + opening_{k-1} + H_beam; uprights 0.15–0.30 m above the top beam. Loads: GMA
pallets (NVIDIA SM_PaletteA scaled to 48x40 / 48x48 / 40x36 in, 5.5 in tall) with carton stacks (uniform / stepped,
optional shrink wrap = translucent OmniPBR), 55-gal drums, wire-mesh bins, wooden crates. 42 in frames: centred, 3 in
front/rear overhang; 48 / 36 in frames: flush. Load tops 4–8 in below the beam above; top tier >= 1 in below the
sprinkler buffer. Traps: A (two 40 in loads pushed to the uprights: 10/22/34 in centre gap), B (144 in bay, 2 of 3
loaded, 46–52 in open), C (42 in frames, 12 in spacer → exactly 6 in longitudinal flue), D (ESFR, top deck 42–54 in below
the deflectors). Slot signs (2-digit, as §12/13) on the front beam faces.
**Physics:** each load is one rigid body with a box collider (props' own mesh colliders removed), 90 PhysX steps,
settled poses written back as static; post-settle audit (flues, upright clearances, longitudinal flues, sprinkler
clearance, support, beam clearance) → scene re-sampled if it fails (none did; loads settle 2 mm onto the beams, shift 0).
**Sensors:** Nova Carter; camera 1280x960, 90° HFOV; OS0-128 (intensity + channel id). Per run one aisle sweep
(0.5–1.2 m/s, 6 keyframes 1 s apart, side-facing camera, lateral/yaw jitter) + up to 6 stationary views aimed at trap
slots (one per trap type first); upper tiers (deck > 2 m) are viewed from a 2.8 m telescoping mast (labels on top beams
are unreadable from 1 m). Lighting / colours / wrap specularity randomised per scene.
**Queries per frame** (only for slots whose sign is readable and gaps >= 8 in, >= 60 % visible): task 1 (YES / NO_CODE /
NO_COLLISION sampled 2:2:1, trap queries first, reason + margin), task 2 (legal vs naive count of 40x48x48 in loads per
slot and over the view), task 3 (max legal width per gap, height on top tier). Ground truth from settled box geometry.

**Pilot result (seed 0):** 6 scenes, 104 frames, 812 queries; task 1: 180 YES / 191 NO_CODE / 102 NO_COLLISION
(38/40/22 %); traps A, B, C, D all present with the expected labels. Audits: 2180 checks, all pass. LiDAR points of loads
<= 2.4 cm (p99) outside their box; LiDAR/image labels agree 98.9–99.7 %. ~30 s per scene, ~9.4 MB per frame.

**Open for the full run:** catalog coverage (pilot hit 4 of 9 pairs: traps B/C force 144 in / 42 in racks); settling is
trivial with box colliders (forklift placement noise would make the audit meaningful); task 4 + 2 cm voxel export not
done; sweeps are static keyframes (no LiDAR motion skew); OS0 only; depth stored float32 (uint16 mm would be ~4x smaller).
Longitudinal flue of a candidate with no back-to-back load behind it is measured to the opposing frame's rear face.

**Update 2026-11-24 (user): protocol simplified.** Every rack row has exactly 3 tiers (`warehouse_protocol.N_TIERS`).
Camera back to a fixed rig: 1.0 m, LiDAR 25 cm above it (the 2.8 m mast for upper-tier views is removed). Trap D is now
infeasible (3 tiers put the top deck at <= ~4.0 m; the lowest deflector, 20 ft ceiling, is ~5.8 m, so the top-tier gap
is >= 72 in, not 42-54 in) and is dropped from the trap combos; planning a scene with trap D raises an error.
Review scene: `isaac_sim_scenes/code_rack_review/scene_000` (traps A + C, 18 frames, 127 queries). The 6-scene
`code_rack_pilot/` above was made with 3-5 tiers and the mast and is superseded.
**Update 2026-11-24 (user): viewpoints = one stationary view per front-row bay** (sweeps and trap-aimed views removed):
robot centred on the bay, facing it squarely, rear 0.55 m from the opposite rack face; camera 2.35–3.05 m from the bay
face (90° HFOV covers 4.7–6.1 m, i.e. the whole bay with both uprights), pitch centres floor .. top deck + 1 m.
Review scene: 8 views, every front slot sign readable. Lighting floor raised (high-bay scale 0.7–1.8, dome 80–250).
Candidate loads capped at 84 in tall.
**Update 2026-11-24 (user): LiDAR point clouds exported per frame and per scene.** frames/NNNN/: `lidar.npy` (N,3, LiDAR
frame, as §10–13), `lidar_labels.npy` (-> `frame.json lidar.label_names` = scene `label_names`), `lidar_intensity.npy`,
`lidar_channel.npy` (ring 0–127), `lidar_world.ply` (world frame, binary PLY with intensity/label/channel; checked equal to
lidar.npy @ T_world_lidar within 1e-6 m). Scene: `lidar_world_merged.ply/.npz` (all views + frame id), `lidar_preview.png`
(top view, per-row views by category, LiDAR projected into frame 0). Poses live in `frame.json`, not `scene.json`, so the
older tools (lidar_3d.py etc.) need that path changed. Replaces the earlier `lidar.npz`.
**Update 2026-11-24 (user): lighting copied from warehouse_slot_scenes** (NVIDIA `warehouse_multiple_shelves.usd`): no dome,
default white; ceiling lamps 2.0 x 0.28 m (invisible) on a 4.9 m grid, two 4 x 10 m area fills, a distant light at 3000;
lamp/fill intensities = reference x LIGHT_GAIN 0.5 (our room is smaller and enclosed). Floor / walls / ceiling now in the
reference's dark tones (navy floor, mid-grey walls, dark ceiling). Lighting randomisation removed. Image brightness of
the review scene: mean 75, p10 9, p90 147 (reference 59 / 4 / 163; ours shows more close-up cartons).
**Update 2026-11-24 (user): every query states the bay dimensions** (catalog clear width between uprights x frame depth, the slot's tier and clear opening to the beam above, or "top tier"); also stored as `bay` in each query.
