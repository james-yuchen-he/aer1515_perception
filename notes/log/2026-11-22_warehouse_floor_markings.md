# 2026-11-22 — Warehouse scenes with floor markings (4 paired scenes)

**Question / goal:** make the warehouse floor more cluttered with typical floor markings, in particular
pallet-shaped distractors (empty bay outlines) for "pallet" prompts and pointing models.

**Setup**
- Code: `scene_sim/floor_markings.py` (new, PIL/numpy) + `--markings` in `scene_sim/sim_warehouse.py`
  (`mat_floor_marked`, `build(..., markings)`); description in `notes/scene_simulation.md` §8.1.
- Markings are painted into one floor texture (5 mm texels) and mixed into the concrete material by an alpha map;
  **no new geometry, own random generator** (`[seed, 1000 + scene, attempt]`).
- Command: `python scene_sim/sim_warehouse.py --n 4 --seed 7 --markings --out warehouse_marked_scenes` (blender env).
  Output `warehouse_marked_scenes/` (+ `generation.log`, `overview_pairs.png`). Runtime 5 min 5 s.
- Development: one texture test (bay IDs were never drawn: the text check ran after the bay's own clearance was
  blocked; fixed) and one low-sample render of scene_000.

**Results**
- **Paired with `warehouse_scenes/scene_000–003`:** `lidar.npy`, `lidar_labels.npy`, camera and pallets are
  byte-identical for all 4 (checked with `cmp` / scene.json comparison). Only `rgb.png` differs.

| scene | pallets | answers | bays (empty) | route | arrows | other |
|---|---|---|---|---|---|---|
| 000 | 2 | 3, 3 | 2 (+3) | — | — | 3 rack-end hazard, 2 keep-clear, 3 words |
| 001 | 2 | 1, 2 | 2 (+2) | yes, STOP | 3 | 4 rack-end hazard, 2 keep-clear, 2 words |
| 002 | 1 | 5 | 1 (+1) | yes, zebra | 3 | 1 rack-end hazard, 1 keep-clear, 1 word |
| 003 | 1 | 3 | 1 (+2) | — | — | 1 rack-end hazard, 1 keep-clear, 2 words |

- Plus wear in every scene: saw-cut joints, 8–19 tyre marks, 3–8 stains, worn paint.
- Figure: `warehouse_marked_scenes/overview_pairs.png` — *"Left: original warehouse scenes; right: the same scenes
  with floor markings (pallet bays with IDs, empty bays, forklift lane, arrows, hazard zones, wear)."*

**Interpretation**
- A controlled pair: any change in a front end's result between `warehouse_scenes/scene_k` and
  `warehouse_marked_scenes/scene_k` is caused by the floor markings alone; the backend input from the LiDAR is the same.
- Empty bays are the strongest new distractor (pallet-shaped rectangles on the floor, sometimes in a row with the
  occupied bays). Bay outlines also run right along the pallet edges, which may pull mask boundaries outwards.
- Markings are placed over the whole room, so the amount in frame varies: scenes 000/001 show many, 002/003 few
  (mostly the bays around the pallet). The LiDAR does not see paint (no intensity channel), so the markings test the
  image front ends only.

**Next**
- Run SAM 3 "pallet" + `masks_to_surface.py` on the marked scenes and compare per pallet with the unmarked runs
  (`results/2026-11-21_164406_sam3_pallet`, `…_164546_masks_to_surface`).
- If more clutter in frame is wanted: bias marking placement towards the camera's view of the floor.
