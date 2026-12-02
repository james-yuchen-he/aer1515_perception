# 2026-11-21 — SAM 3 "pallet" masks as seeds for the LiDAR backend (8 simple scenes, 10 pallets)

**Question:** use every pixel of each SAM 3 "pallet" mask as a seed for the unchanged backend. How much of each
pallet's LiDAR-visible free deck is recovered, compared with oracle seeds and with RoboPoint points (F10)?

**Setup**
- Masks: `results/2026-11-21_150809_sam3_pallet/` (not re-run; 10 masks, one per pallet).
- Code: `lidar_backend/masks_to_surface.py` (new). Mask eroded by 3 px, seeds on a 6 px grid inside it
  (120–1800 seeds per mask) → `points_to_surface.backend` (estimate_from_seeds → occupancy grid → FREE samples).
  Each mask's surface is assigned to its best-matching pallet; scored per pallet (F@2cm vs LiDAR-visible deck), a
  pallet with no mask scores 0. Baseline: oracle seeds on the same pallet. Diagnostics: truth category of the
  seed-neighbour LiDAR points, plane height and tilt.
- Run folder: `results/2026-11-21_151555_masks_to_surface/` (`masks_to_surface.json`, per-scene png, `sheet.png`).
  Runtime 5 s. Not tuned: erosion and stride were set once and not varied.

**Results**

| scene | pallet | SAM 3 F@2cm (P / R) | oracle F@2cm | seed-neighbour pts on deck top | plane tilt |
|---|---|---|---|---|---|
| pallet_scenes/000 | P0 | 0.99 (1.00 / 0.98) | 0.94 | 71% | 0.1° |
| pallet_scenes/001 | P0 | 0.99 (1.00 / 0.98) | 0.99 | 75% | 0.1° |
| pallet_scenes/002 | P0 | 1.00 (1.00 / 0.99) | 0.99 | 68% | 0.1° |
| pallet_scenes/003 | P0 | 0.99 (1.00 / 0.98) | 0.98 | 53% | 0.6° |
| multi/000 | P0 | 0.98 (0.99 / 0.96) | 0.98 | 71% | 0.2° |
| multi/000 | P1 (small, far) | 0.81 (1.00 / 0.68) | 0.85 | 42% | 3.7° |
| multi/005 | P0 | 0.93 (1.00 / 0.87) | 0.94 | 41% | 0.6° |
| multi/005 | P1 | 0.90 (0.98 / 0.84) | 0.95 | 39% | 0.8° |
| multi/006 | P0 | 0.99 (1.00 / 0.99) | 0.99 | 62% | 0.1° |
| multi/012 | P0 | 0.98 (1.00 / 0.96) | 0.76 | 46% | 0.1° |

- **Mean F@2cm over 10 pallets: 0.955 (SAM 3) vs 0.937 (oracle)**; mean P 0.995, R 0.923. Every pallet got an
  estimate on the right surface (plane within 0.35 cm of the true deck height).
- Compare RoboPoint on the same scenes (F10): 0.605 per scene, second pallets 0. SAM 3 removes all three RoboPoint
  failure sources here: no wrong surface, no small-patch tilt (except multi/000 P1), every pallet covered.
- The masks are far from pure deck: only **39–75%** of the seed-neighbour LiDAR points are on the deck top; the
  rest are pallet sides / blocks, floor (10–17%, the LiDAR's 25 cm offset projects floor points into the mask
  rim) and box sides. RANSAC still picks the deck because it is the largest plane among them.
- SAM 3 beats the oracle on pallet_scenes/000 (0.99 vs 0.94) and multi/012 (0.98 vs 0.76): mask seeds also cover
  deck strips that are cut off by boxes and hold no "empty slot" (the oracle only seeds empty slots), and they span
  the whole pallet, so the first plane is level.
- Weakest: multi/000 P1 — small and far (5.5k px mask, 65 surface points), 3.7° tilt, recall 0.68. Same
  small-patch effect as F10, now caused by distance instead of point placement.
- Figure: `sheet.png` — *"Free surface estimated from SAM 3 'pallet' masks (left: mask outline and FREE surface,
  one colour per mask; right: visible deck found (green) / missed (blue), estimate wrong (red), 2 cm tolerance)."*

**Interpretation**
- On clean renders, "segment the pallet, let LiDAR find the deck plane inside it" is as good as or better than
  oracle points. The plane fit is what turns a "pallet" mask (which includes the sides) into a deck surface, so
  the mask does not need to be exactly the free deck.
- The front end is no longer the bottleneck on these scenes; remaining losses are backend ones (small/far pallet
  tilt, slivers, notch).
- Caveats: 8 easy scenes (uniform floor, no clutter, good views, ≤ 2 pallets); oracle comparison numbers differ
  slightly from F10 because F10 scored only the RoboPoint target pallet.

**Next**
- Run on all 20 multi-pallet scenes incl. hard views (54 pallets) — the real test.
- Backend: iterate refit → regrow (multi/000 P1).
- Harder images (clutter, other wooden objects, real photos) to see where SAM 3 "pallet" breaks.
