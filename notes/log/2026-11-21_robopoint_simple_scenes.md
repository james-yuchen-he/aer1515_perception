# 2026-11-21 — RoboPoint front end on 8 simple scenes: where do its points land?

**Question:** first look at the RoboPoint front end on its own (no LiDAR): does it point at empty pallet surface?

**Setup**
- Scenes (8): `pallet_scenes/scene_000–003` (1 pallet each), `pallet_multi_scenes/scene_006, 012` (1 pallet),
  `scene_000, 005` (2 pallets, good views).
- RoboPoint 13B 4-bit, greedy; same prompt everywhere: *"Pinpoint several points within the vacant space on the
  pallet where another box could be placed."* Model load + 8 answers: 39 s.
- Check: `point_landing.py` traces each pixel's camera ray through the true scene → first hit (empty slot / deck
  between slots / box / off pallet) and whether it passes through the free space above an empty slot.
- Run folder: `results/2026-11-21_robopoint_simple_scenes/` (`robopoint_pallet.json` per scene,
  `landing_pallet.json`, `robopoint_pallet_landing.png`, `landing_pallet_sheet.png`).

**Results** — 18 of 29 points (62%) first hit an empty slot; 5 of 8 scenes all/mostly on an empty slot.

| scene | pallets / empty slots | where the points land | empty slots marked |
|---|---|---|---|
| pallet_scenes/000 | 1 / 6 | 3/3 on a box, at exactly (0.5, 0.5) | 0/6 |
| pallet_scenes/001 | 1 / 6 | 4/4 empty slot | 1/6 |
| pallet_scenes/002 | 1 / 3 | 3 empty slot, 1 deck between slots | 2/3 |
| pallet_scenes/003 | 1 / 2 | 3/3 border strip beside an empty slot | 0/2 |
| multi/006 | 1 / 3 | 3/3 empty slot | 1/3 |
| multi/012 | 1 / 1 | 3/3 the only empty slot (between box rows) | 1/1 |
| multi/000 | 2 / 4 | 5 empty slot, 1 deck between slots | 1/4 |
| multi/005 | 2 / 2 | 3/3 off pallet (front side face of near pallet) | 0/2 |

- Every answer is one tight row of 3–6 points (30–70 px wide, 1–19 px tall). 6 of 27 empty slots marked in total.
- The four single-pallet answers are identical to the 2026-11-19 run (greedy decoding).
- Figure: `landing_pallet_sheet.png` — *"RoboPoint's points on 8 simple scenes, coloured by first hit; top-down:
  where each ray lands."*

**Interpretation**
- As a **seed** for the backend it is usable in 6/8 scenes ("deck between slots" still seeds the right plane); bad
  seeds: on a box (000), off the pallet (005).
- As an **enumerator** it is weak: one free region per image. Counting must come from growing the seed (SAM or
  LiDAR region growing).
- Centre bias can't be separated here (all clusters at x 0.31–0.62, y 0.37–0.63, pallets also mostly central);
  pallet_scenes/000 = exact image centre looks like a default output.

**Next:** prompt variants ("all the vacant spaces", "on each pallet", one pallet at a time); Molmo on the same 8
scenes; then the off-centre / multi-pallet scenes.
