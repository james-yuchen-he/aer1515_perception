# 2026-11-21 — Warehouse scene dataset (8 scenes, racks + labelled goods + 1–2 pallets)

**Question / goal:** the simple scenes have an empty grey background, which is the easy case for SAM 3 "pallet" (F11,
F12). Build more realistic, cluttered scenes: tall racks along the walls with assorted labelled boxes, 1–2 pallets
in the middle of the room, pallets still in good view of camera and LiDAR.

**Setup**
- Code: `scene_sim/sim_warehouse.py` (new); full description in `notes/scene_simulation.md` §8. Pallet building moved
  from `sim_pallet_multi.build` into `add_pallet()` (shared); regenerated `pallet_multi_scenes/scene_000` was
  byte-identical afterwards (lidar.npy, lidar_labels.npy).
- Command: `python scene_sim/sim_warehouse.py --n 8 --seed 7` (blender env). Output `warehouse_scenes/`
  (+ `generation.log`, `overview.png`, `_label_textures/`). Runtime 8 min 44 s.
- Development: two test rounds in the scratchpad (not kept). Round 1: overexposed (260 W lights in a closed room),
  sparse racks. Round 2: lights 70 W, darker floor, denser racks; one scene failed coverage (near pallet inside the
  LiDAR blind cone, 16 min for 2 scenes). Fix: `slots_in_lidar_fov` pre-check (all empty-slot corners above −43°
  from the LiDAR) before simulating the LiDAR; rack-fraction threshold 0.20 → 0.15.

**Results**

| scene | pallets | answers | worst slot coverage | rack share of image | rack items | labels | rack rows |
|---|---|---|---|---|---|---|---|
| 000 | 2 | 3, 3 | 1.00 | 0.16 | 139 | 60 | 4 |
| 001 | 2 | 1, 2 | 0.78 | 0.18 | 125 | 72 | 4 |
| 002 | 1 | 5 | 1.00 | 0.16 | 78 | 33 | 2 |
| 003 | 1 | 3 | 1.00 | 0.15 | 113 | 50 | 3 |
| 004 | 2 | 1, 1 | 0.89 | 0.18 | 111 | 57 | 4 |
| 005 | 1 | 1 | 1.00 | 0.16 | 136 | 65 | 3 |
| 006 | 1 | 2 | 0.89 | 0.15 | 127 | 63 | 4 |
| 007 | 1 | 2 | 1.00 | 0.15 | 65 | 40 | 3 |

- 11 pallets, 25 empty slots in total; all 8 scenes are good views (coverage ≥ 0.75), reached within 0–7 retries.
- Racks fill 15–18% of the image (the camera looks down at the pallets, so mostly the lower 1–2 rack levels show).
- Figure: `warehouse_scenes/overview.png` — *"The eight warehouse scenes: racks with labelled boxes and totes along
  the walls, 1–2 partly loaded pallets in the middle."*

**Interpretation**
- The background now has many box-like objects (rack goods, same cardboard look as pallet boxes) and steel shelves
  with horizontal surfaces — distractors for both "pallet" segmentation and "free surface" pointing.
- Still idealised: clean geometry, no pallets in the racks, no people / forklifts / wrap; LiDAR as before.

**Next**
- Run SAM 3 "pallet" + `masks_to_surface.py`, and RoboPoint, on these scenes; compare with the simple scenes.
- Possibly harder variants: pallets stored in the racks (a "pallet" distractor), pallets near the racks.
