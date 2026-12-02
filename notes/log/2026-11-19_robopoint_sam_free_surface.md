# 2026-11-19 — RoboPoint → SAM → LiDAR free surface on single-pallet scenes

Backfilled 2026-11-21 from the transcript and the saved outputs.

**Question:** on a pallet, does RoboPoint point at an empty slot, and does expanding its points with SAM and
cutting the mask down with LiDAR recover the free surface and the count?

**Setup**
- Data: `pallet_scenes/scene_000–003` (4 single-pallet scenes, `scene_sim/sim_pallet.py --n 4 --seed 0`).
- RoboPoint 13B 4-bit: *"Pinpoint several points within the vacant space on the pallet where another box could be
  placed."*
- Scoring of points: `pallet_points_eval.py` (camera ray through the true scene; since superseded by `point_landing.py`).
- SAM ViT-Base with RoboPoint's points as prompts (`sam_mask.py`); 3 candidate masks.
- `free_surface.py`: camera-visible LiDAR in the mask → RANSAC plane → each mask pixel projected onto the plane and
  kept if its nearest LiDAR points lie on the plane → LiDAR returns 4 cm–box height above the plane mark boxes →
  greedy packing of the box footprint (both orientations). Mask choice: the one with the largest free area (no
  ground truth used).
- Run folder: `results/2026-11-19_robopoint_sam_free_surface/` (reconstructed `command.txt`).

**Results**

| scene | empty slots | RoboPoint points | surface found | boxes that fit (estimate) |
|---|---|---|---|---|
| 000 | 6 | 3/3 on a box, at exactly (0.500, 0.500) | box tops (0.345 m) | 2 (wrong surface) |
| 001 | 6 | 4/4 on one empty slot | deck (0.144 m) | 4 (back 2 slots out of view) |
| 002 | 3 | 4/4 over two empty slots | deck | 2 (back-left only partly covered) |
| 003 | 2 | 3/3 on the border strip, 2–5 cm outside an empty slot | deck | 2 (correct) |

- Points: 8 of 14 mark an empty slot. Plane height within 3 mm when on the deck.
- SAM's top-rated masks were 1–2 slats (0 boxes everywhere); the largest-free-area rule picked the whole-pallet mask
  every time.
- Figures: `robopoint_pallet_eval.png` (*"RoboPoint's points on the four single-pallet scenes; green = marks an empty
  slot"*), `free_surface_pallet.png` (*"Free surface recovered from RoboPoint + SAM + LiDAR"*).

**Interpretation**
- Segmentation turns "one point" into "the whole visible free area": counts are right for everything the camera sees
  when RoboPoint lands on the deck (3/4); hidden deck makes the estimate a **lower bound**.
- A point on a box gives you the box tops (000) — needs a wrong-surface check.
- Fixes found by looking at top-down plots: obstacle margin 4 → 1 cm for packing (slots are only 2–4 cm larger than
  a box), drop pallet side-face pixels, fill slat-gap holes.

**Next** → more varied scenes (multi-pallet dataset), and a backend that works per pallet in any orientation.
