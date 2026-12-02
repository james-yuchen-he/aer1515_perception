# 2026-11-20 — One-number surface score: F@2cm against the LiDAR-visible deck

**Question:** a single number for how well the backend recovers the free surface, against ground truth = all deck
the LiDAR could see.

**Setup**
- Metric choice and definition: `notes/lidar_backend.md` (Surface score) and `notes/decisions.md`.
- Data: `pallet_multi_scenes/scene_000–019`, oracle seeds, 54 pallets.
- Code: `lidar_backend/eval_surface.py --plot`. Run folder: `results/2026-11-20_surface_fscore/`
  (`surface_eval_results.json`, `surface_eval_p<k>.png`). Runtime 11 s.

**Results** (mean F@2cm; precision / recall over pallets with an estimate)

| view | all pallets | with an estimate | P / R (with an estimate) |
|---|---|---|---|
| good | 0.916 (27) | 0.916 (27/27) | 0.996 / 0.855 |
| partial | 0.704 (12) | 0.938 (9/12) | 0.998 / 0.889 |
| hard | 0.378 (15) | 0.709 (8/15) | 0.872 / 0.610 |
| all | 0.719 (54) | 0.883 (44/54) | 0.974 / 0.817 |

- Medians for good views: F@1/2/5 cm = 0.87 / 0.93 / 0.97.
- The 10 pallets with no estimate still have 1.8 m² of LiDAR-visible deck in total.
- Figures: `.../scene_007/surface_eval_p1.png` (*"Recall 0.58: most of the visible free deck is a thin edge strip"*),
  `.../scene_002/surface_eval_p1.png` (*"F@2cm 0.93; missed = margins, gaps between boxes, the inner-corner notch"*).
  Colours: green = truth found, blue = truth missed, red = estimate wrong.

**Interpretation**
- Precision ≈ 1 except the wrong-surface case **009 P1, which scores exactly 0** — the metric catches it.
- Recall is lost mostly to **thin slivers** (2–5 cm margins, 2–4 cm gaps between boxes, inner corners), eaten by
  box masking/closing. They are real visible deck but can never hold a box.
- "All pallets" scores the whole camera + LiDAR system (no seed → 0); "with an estimate" isolates the backend.

**Next / open decision:** whether recall should ignore slivers (e.g. morphological opening of the ground truth to
regions ≥ ~10 cm wide) — proposed reporting both, with the opened one as the placement headline. Not decided yet.
