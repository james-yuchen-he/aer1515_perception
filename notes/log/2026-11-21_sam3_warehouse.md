# 2026-11-21 — SAM 3 "pallet" + LiDAR backend on the warehouse scenes (8 scenes, 11 pallets)

**Question:** does the SAM 3 "pallet" front end (F11, F12) still work with a cluttered warehouse background (racks,
~65–140 cardboard boxes / totes, labels), and does the backend handle the new scenes?

**Setup**
- Masks: `sam3_masks.py warehouse_scenes/scene_00{0..7} --prompts pallet` → `results/2026-11-21_164406_sam3_pallet/`.
- Backend: `lidar_backend/masks_to_surface.py results/2026-11-21_164406_sam3_pallet` →
  `results/2026-11-21_164546_masks_to_surface/` (unchanged settings: 3 px erosion, 6 px seed grid).
- **Backend bug found and fixed** (`surface_ransac.objects_on_surface`): a cluster of above-deck points counted as
  "standing on the deck" if any point was within 8 cm of the deck *horizontally*, at any height. The warehouse has a
  ceiling directly above every pallet; ceiling + walls + racks form one connected cluster, so the whole room (93,590
  points in scene_002) became "objects on the pallet", the footprint rectangle covered the room and the grid had no
  FREE cells → F = 0 for SAM 3 *and* oracle on 5 of 11 pallets. Fix: touching points must be ≤ `TOUCH_MAX_H` = 0.5 m
  above the deck. Regression check: oracle occupancy results on all 44 multi-pallet estimates and the simple-scene
  SAM 3 run are byte-identical to before. The buggy run folder (…_164425_masks_to_surface) was deleted.

**Results**

SAM 3 masks: **11/11 pallets found, one mask each, no false positives** on racks, rack boxes or totes (scores
0.95–0.98). Mask pixels: 59% free deck top, 40% pallet side, 0.2% box, 0.4% floor/other; vs free deck top
IoU 0.58 (P 0.59, R 0.97) — same pattern as the simple scenes (IoU 0.63).

| scene | pallet | SAM 3 F@2cm (P / R) | oracle F@2cm |
|---|---|---|---|
| 000 | P0 / P1 | 0.98 (1.00 / 0.96) / 1.00 (1.00 / 0.99) | 0.98 / 0.99 |
| 001 | P0 / P1 | 0.98 (1.00 / 0.96) / 0.92 (1.00 / 0.85) | 0.72 / 0.89 |
| 002 | P0 | 0.99 (1.00 / 0.98) | 0.97 |
| 003 | P0 | 0.99 (1.00 / 0.99) | 0.99 |
| 004 | P0 / P1 | 0.94 (0.99 / 0.89) / 0.92 (1.00 / 0.86) | 0.82 / 0.92 |
| 005 | P0 | 0.97 (1.00 / 0.95) | 0.91 |
| 006 | P0 | 0.97 (1.00 / 0.93) | 0.94 |
| 007 | P0 | 0.96 (0.98 / 0.94) | 0.96 |

- **Mean F@2cm 0.964 (SAM 3) vs 0.916 (oracle)**, mean P 0.996, R 0.935 (simple scenes: 0.955 vs 0.937).
- Every plane within 0.16 cm of the true deck height, tilt ≤ 0.45°. 40–69% of seed-neighbour LiDAR points are deck
  top; background points (floor / racks) 3–20%.
- SAM 3 ≥ oracle on every pallet; the largest gaps (001 P0 0.98 vs 0.72, 004 P0 0.94 vs 0.82, 005 0.97 vs 0.91) are
  again deck strips cut off from the empty slots by boxes, which only the mask seeds reach.
- Figures: SAM 3 masks `results/2026-11-21_164406_sam3_pallet/sheet.png` — *"SAM 3 'pallet' masks in the warehouse
  scenes; yellow = true free deck top."*; surfaces `results/2026-11-21_164546_masks_to_surface/sheet.png`.

**Interpretation**
- The cluttered background does not disturb SAM 3 "pallet": racks and rack goods are never segmented, and box
  exclusion stays clean. The front end + backend result is essentially unchanged from the simple scenes.
- The only failure was the backend's own assumption of an open sky — a real indoor issue that the earlier scenes
  could not expose. Worth listing as a lesson: realistic scenes found a backend bug, not a front-end one.
- Still easy for the segmenter in one respect: no pallets in the racks, so "pallet" has no distractor of its own kind.

**Next**
- Harder warehouse variants: empty / loaded pallets stored in the racks or stacked by the wall (does SAM 3 then
  return them too, and does the backend pick the right one?), pallets near racks, partial occlusion.
- RoboPoint on the warehouse scenes for comparison.
