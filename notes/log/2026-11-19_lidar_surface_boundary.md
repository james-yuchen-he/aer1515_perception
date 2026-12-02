# 2026-11-19 — LiDAR backend: deck plane and pallet boundary from oracle seeds

**Question:** given perfect pixel seeds on the free deck, how well does a simple RANSAC + region-growing backend
recover each pallet's deck plane, footprint and edges?

**Setup**
- Data: `pallet_multi_scenes/scene_000–019` (54 pallets).
- Code: `lidar_backend/surface_ransac.py` (method: `notes/lidar_backend.md`, steps 0–8).
- Run folder: `results/2026-11-19_surface_ransac/` (`surface_ransac_results.json`, `surface_ransac_p<k>.png`).

**Results** (44 pallets estimated; 10 not: 7 with no camera-visible empty slot, 3 with < 10 LiDAR points near the seeds)

| view | n | median \|height error\| | median share of surface points on this deck | median free-deck coverage | median \|angle error\| | rect precision | rect recall |
|---|---|---|---|---|---|---|---|
| good | 27 | 0.2 cm | 96% | 57% | 0.4° | 98% | 94% |
| partial | 9 | 0.1 cm | 98% | 63% | 0.3° | 99% | 97% |
| hard | 8 | 0.4 cm | 86% | 26% | 0.7° | 99% | 81% |

Side evidence (176 sides):

| label | n | median position error | true edge inside the bracket |
|---|---|---|---|
| edge located | 83 | +0.1 cm | 78/83 |
| edge bracketed | 82 | −2.2 cm (bracket median 18 cm) | 78/82 |
| blocked | 7 | −20.9 cm | — |
| unknown | 4 | −20.2 cm | — |

Failures: **009 P1** wrong surface (box tops, +20.8 cm, angle 17.6°); **008 P1** 3.8 cm (1 seed, 11 points, 5° tilt);
**011 P3** rectangle 11° off.

Figures: `results/2026-11-19_surface_ransac/pallet_multi_scenes/scene_002/surface_ransac_p0.png` (*"Oracle seeds,
LiDAR surface points and the fitted plane; top-down view vs the true pallet"*), `.../scene_016/surface_ransac_p2.png`
(*"Fitted footprint with per-side edge evidence"*).

**Interpretation**
- With good seeds the geometry is essentially solved: mm-level height, sub-degree orientation.
- "Low coverage" is mostly **occlusion**, not error — the unseen deck becomes UNKNOWN and sets the gap between lower
  and upper bounds on the count.
- "edge bracketed" intervals are honest (true edge inside 95% of the time); they should feed the upper bound.
- The undetected wrong-surface case (009 P1) is the main risk; a check "is there a larger plane one box height
  below?" would catch it (not implemented).
- Design iterations: deck-only min-area rectangle rotated 30–40° under diagonal shadows; a boundary-alignment
  orientation was worse (5° median) and reverted; final uses deck + boxes.

**Next** → occupancy grid inside the footprint.
