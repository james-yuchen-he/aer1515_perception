# 2026-11-21 — RoboPoint points as seeds for the LiDAR backend (8 simple scenes)

**Question:** replace the oracle seeds with RoboPoint's points: how much of the LiDAR-visible free deck does the
unchanged backend recover, compared with oracle seeds on the same pallet?

**Setup**
- Points: RoboPoint answers from `results/2026-11-21_robopoint_simple_scenes/` (not re-run). 8 scenes:
  `pallet_scenes/000–003`, `pallet_multi_scenes/000, 005, 006, 012`.
- Code: `lidar_backend/points_to_surface.py` (new). Points → `surface_ransac.estimate_from_seeds` (new function,
  split out of `estimate_pallet`; oracle results verified byte-identical afterwards) → occupancy grid → FREE samples
  → F@2cm against each pallet's LiDAR-visible deck; target = best-matching pallet (or most footprint overlap if
  F = 0). Baseline: oracle seeds on the same target pallet.
- Run folder: `results/2026-11-21_105350_points_to_surface/` (`points_to_surface.json`, per-scene
  `points_to_surface.png`, `sheet.png`, `diag_plane_tilt.py/.txt`). Runtime 4 s.

**Results**

| scene | RoboPoint points land on | surface found (height vs deck) | F@2cm (P / R) | oracle F@2cm |
|---|---|---|---|---|
| pallet_scenes/000 | box ×3 | box tops (+20.2 cm) | 0.00 | 0.94 |
| pallet_scenes/001 | empty slot ×4 | deck (0.0) | 0.84 (1.00 / 0.72) | 0.99 |
| pallet_scenes/002 | empty slot ×3, deck ×1 | deck (−0.4) | 0.90 (0.99 / 0.83) | 0.99 |
| pallet_scenes/003 | deck between slots ×3 | deck (−0.2) | 0.97 (1.00 / 0.95) | 0.98 |
| multi/000 (2 pallets) | empty slot ×5, deck ×1 | deck of P0 (−0.1) | 0.69 (1.00 / 0.53) | 0.98 |
| multi/005 (2 pallets) | off pallet ×3 | floor (−14.0) | 0.00 | 0.95 |
| multi/006 | empty slot ×3 | deck (0.0) | 0.46 (0.99 / 0.30) | 0.99 |
| multi/012 | empty slot ×3 | deck (−0.2) | **0.97** (0.99 / 0.95) | 0.76 |

- Mean F@2cm **0.605 (RoboPoint) vs 0.948 (oracle)**; over the 6 scenes where the points are on the deck:
  **0.807 vs 0.949**. Precision ≥ 0.99 whenever the right surface was found.
- In both 2-pallet scenes the second pallet gets nothing (F = 0): one point cluster → one surface.
- **Plane tilt diagnosis** (`diag_plane_tilt.txt`): RoboPoint's 3–6 points give 23–47 seed-neighbour LiDAR points
  spanning only 16–44 cm, so the first RANSAC plane is tilted **1.3–7.5°** (oracle seeds span 31–164 cm: 0.2–0.7°,
  except 012 with 4 seeds in one slot: 2.7°). `grow_surface` keeps points within 1.5 cm of that plane, so a tilted
  plane stops growing a short way from the seeds. One extra refit + regrow nearly doubles the surface: multi/006
  104 → 170 points, multi/000 170 → 306 (oracle 339).
- Figure: `sheet.png` — *"Free surface estimated from RoboPoint's points (cyan, left) and vs the LiDAR-visible deck of
  the target pallet (green found / blue missed / red wrong, right)."*

**Interpretation**
- Three separate failure sources, in order of impact:
  1. **Wrong surface from a bad point** (2/8: box tops, floor) → F = 0. The backend has no check; precision on the
     wrong surface is 0, so a "larger plane one box height below / deck-height prior" check would catch both.
  2. **Small seed patch → tilted plane → under-grown surface** (006, multi/000, partly 001/002). This is a backend
     weakness that oracle seeds hid (they spread over all empty slots). The same effect explains the one case where
     RoboPoint beat the oracle (012: oracle had the narrower, more tilted seed patch).
  3. **One region per answer**: deck separated by boxes (pallet_scenes/001 far strip) and second pallets are never
     reached by region growing from a single cluster.
- Where the points are on the deck and the plane is level (003, 012), RoboPoint seeds are as good as the oracle.

**Next**
- Backend fix (proposed, not applied): iterate refit → regrow until the surface stops growing (and/or a tilt
  limit), then re-run oracle + RoboPoint to see how much of the 0.81 → 0.95 gap closes.
- Wrong-surface check; then front ends that cover multiple regions (SAM masks, per-pallet prompts).
