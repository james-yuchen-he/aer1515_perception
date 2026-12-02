# 2026-11-19 — Occupancy grid (FREE / OCCUPIED / UNKNOWN) per pallet

**Question:** inside each estimated footprint, which cells are observed bare deck, which are boxes, and which are
unknown — and how trustworthy is FREE?

**Setup**
- Data: `pallet_multi_scenes/scene_000–019`, oracle seeds; 44 pallets with an estimate.
- Code: `lidar_backend/occupancy_grid.py` (method: `notes/lidar_backend.md`), 2 cm cells.
- Run folder: `results/2026-11-19_occupancy_grid/` (`occupancy_p<k>.npz/png`, `occupancy_examples.png`,
  `occupancy_results.json` regenerated 2026-11-21 — same code apart from output paths).

**Results** (medians)

| view | n | FREE really bare deck | FREE on a box | FREE off pallet | bare deck found | OCCUPIED really box | box footprint found | unknown share |
|---|---|---|---|---|---|---|---|---|
| good | 27 | 98% | 0% | 2% | 57% | 88% | 70% | 52% |
| partial | 9 | 99% | 0% | 1% | 68% | 88% | 76% | 47% |
| hard | 8 | 99% | 0% | 1% | 46% | 82% | 21% | 70% |

- Before the beam-pair fill (`deck_between_beams`), FREE came out as stripes along the scan rings and only **44%** of
  bare deck was found on good views; with it, **57%**.
- Figure: `occupancy_examples.png` — *"Estimated grids (left) vs truth (right) for four pallets: 015 P0 (90% of bare
  deck found), 016 P2 (over-filled OCCUPIED), 002 P0, 013 P1 (shadow correctly UNKNOWN)."*

**Interpretation**
- FREE is safe to place on (≈ 98–99% precision; the ~2% "off pallet" is 1–2 cm edge slack from noise).
- Missed deck goes to UNKNOWN, not OCCUPIED → conservative lower bound.
- Box footprints are under-observed at range (a box top may get 1–2 rings) → the back of boxes stays UNKNOWN.
- OCCUPIED precision 82–88% reflects closing + noise inflating box edges by a cell or two — matters when slots have
  only 2–4 cm slack. Scene 009 P1 (wrong surface) produces a meaningless grid.

**Next** → counting with lower (FREE) / upper (FREE + UNKNOWN) bounds. Inspecting individual grids raised the
notch question (2026-11-20).
