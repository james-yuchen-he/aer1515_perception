# AER1515 project notes — free-space capacity on pallets

**Question:** given a camera image and a LiDAR scan, how many more boxes of a known size fit on a pallet (single
layer)? A pointing VLM / segmenter proposes the free surface in the image; LiDAR turns it into metric geometry.

**Study design:** four front ends — (1) oracle pixels, (2) RoboPoint / Molmo points, (3) plain SAM, (4) VLM-prompted
SAM — feeding one fixed LiDAR backend, on simulated single- and multi-pallet scenes with exact ground truth.

_Last updated: 2026-11-22 (F16)_

---

## Current findings (claim → evidence)

| # | finding | evidence |
|---|---|---|
| F1 | With oracle seeds the backend recovers the deck plane to **0.2 cm** (median, good views) and the footprint to **0.4°**, 98% precision / 94% recall. | `log/2026-11-19_lidar_surface_boundary.md`, `results/2026-11-19_surface_ransac/` |
| F2 | Per-side edge evidence is honest: "located" edges within ~0.1 cm (median); "bracketed" intervals contain the true edge 78/82 times. | same |
| F3 | FREE cells are safe: **98–99%** are really bare deck, 0% on boxes; missed deck goes to UNKNOWN (conservative). | `log/2026-11-19_occupancy_grid.md`, `results/2026-11-19_occupancy_grid/` |
| F4 | Backend free surface vs LiDAR-visible deck: **F@2cm = 0.916** on good views (P 0.996, R 0.855); 0.883 over all pallets with an estimate. Recall is lost mainly to thin slivers. | `log/2026-11-20_surface_fscore.md`, `results/2026-11-20_surface_fscore/` |
| F5 | Closing with a diamond element plus a scan-ring observation gap creates a **notch in inside corners** next to boxes → systematic lower-bound undercount risk. | `log/2026-11-20_occupancy_notch_diagnosis.md` |
| F6 | RoboPoint (13B, 4-bit) points at an empty slot in **5/8** simple scenes (18/29 points); usable as a seed in 6/8; it marks **one region per image**, never enumerates. | `log/2026-11-21_robopoint_simple_scenes.md`, `results/2026-11-21_robopoint_simple_scenes/` |
| F7 | RoboPoint + SAM + LiDAR on single pallets counts all camera-visible free slots when the point lands on the deck (3/4 scenes); a point on a box yields box tops. | `log/2026-11-19_robopoint_sam_free_surface.md` |
| F8 | Earlier prototypes: LiDAR measurement is cm-accurate given correct points (KITTI gaps +3/+12 cm); the pointer is the bottleneck; RoboPoint shows a centre bias. | `log/2026-11-19_early_prototypes.md` |
| F9 | A LiDAR mounted above the camera is blind to surfaces the camera looks steeply down on (OS0 blind cone below −45°) — constrains viewpoints. | `log/2026-11-19_multi_pallet_dataset.md` |
| F10 | RoboPoint points as backend seeds: mean F@2cm **0.61** vs **0.95** with oracle seeds (8 simple scenes); 0.81 vs 0.95 when the points are on the deck. Losses: wrong surface from bad points (2/8), **tilted plane from the small seed patch** (1.3–7.5°) under-growing the surface, one region per answer. | `log/2026-11-21_robopoint_seeds_to_surface.md`, `results/2026-11-21_105350_points_to_surface/` |
| F11 | SAM 3 with the text prompt "pallet" finds **every pallet** (10/10 in 8 simple scenes, scores ≥ 0.93, no false positives); each mask is the visible pallet body (deck + side faces) **with the boxes cut out**. | `log/2026-11-21_sam3_pallet.md`, `results/2026-11-21_150809_sam3_pallet/` |
| F12 | SAM 3 "pallet" masks as backend seeds: mean F@2cm **0.955** vs **0.937** oracle (10 pallets, 8 simple scenes; P 0.995, R 0.923); right surface on every pallet although only 39–75% of the seed LiDAR points are deck top — the plane fit selects the deck. Weakest: small far pallet (0.81, 3.7° tilt). | `log/2026-11-21_sam3_masks_to_surface.md`, `results/2026-11-21_151555_masks_to_surface/` |
| F13 | No SAM 3 text prompt isolates the free horizontal deck top (7 prompts): the best ("pallet", "pallet deck", "empty pallet surface", "wooden slats") all give the whole pallet body, IoU 0.63 vs the free deck top (P 0.64, R 0.98); "empty space on pallet" / "pallet top" pick box tops; "horizontal surface" picks the floor. A full instruction ("identify horizontal surface on the pallet where one or more box can be placed") is worse (IoU 0.39): top mask = the "pallet" mask, the rest are boxes and boards. SAM 3 knows objects, not geometric/relational attributes → the deck/side split must come from the LiDAR plane. | `log/2026-11-21_sam3_free_surface_prompts.md`, `log/2026-11-21_sam3_sentence_prompt.md`, `results/2026-11-21_152407_sam3_prompts/`, `results/2026-11-21_152856_sam3_sentence_prompt/` |
| F14 | Warehouse scenes (racks, ~100 labelled boxes/totes): SAM 3 "pallet" still finds 11/11 pallets with no false positives; masks → backend F@2cm **0.964** vs **0.916** oracle (P 0.996, R 0.935). Exposed a backend bug (a ceiling above the deck counted as an object on it → F = 0), fixed with a 0.5 m touch-height limit; earlier results unchanged. | `log/2026-11-21_sam3_warehouse.md`, `results/2026-11-21_164546_masks_to_surface/` |
| F15 | Zone grounding (6 zone scenes, signs permuted): RoboPoint "pallet in zone X" picks the pallet under the sign **13/18** (alphabetical position 7/18); when sign and alphabet disagree it follows the sign 7/12 vs 1/12 (p = 0.066 vs guessing), failures drift to the image centre. It points at free space on the right pallet in only **3/18**. SAM 3 "pallet in zone B" returns all three pallets (B ranked first by 0.017). A longer "below the 'ZONE X' sign" instruction fails 3/3. "identify the pallet in zone X" gives the same 13/18; the failures are systematic: a left-position target with a letter other than A goes to the middle pallet (4/4). | `log/2026-11-22_robopoint_zone_permuted.md`, `log/2026-11-22_robopoint_identify_zone.md`, `log/2026-11-22_robopoint_zone_prompt.md`, `log/2026-11-22_sam3_zone_prompt.md`, `results/2026-11-22_121852_robopoint/` |
| F16 | STaR-style set-of-mark (Tag2Text → Grounding DINO → TAP contours + numbers) + **GPT-4o** "identify the pallet in zone A" on the 24 four-zone scenes: right pallet **16/24** (strict scoring 15/24; p = 2e-5 vs 1/4), never the leftmost pallet when A is elsewhere (0/18) → it reads the signs. Errors come from the marks: 3 targets have no pallet mark, 4 answers pick the sign or a floor / group contour wrapped around the pallet. Perception 0.8 s/image. | `log/2026-11-22_star_som_zone4.md`, `results/2026-11-22_173610_star_som/` |

## Known failures / risks
- Undetected **wrong surface** (box tops) — scene_009 P1; needs a "larger plane one box height below?" check.
- 10 of 54 multi-pallet pallets get **no estimate** (7 no camera-visible empty slot, 3 too few LiDAR points).
- Inner-corner notch (F5); OCCUPIED over-fill between boxes (016 P2).
- Simulation is idealised (no LiDAR dropouts, beam divergence, calibration error, lens distortion).

## Open questions / next
1. Backend: iterate refit → regrow (fixes the small-seed tilt, F10) and add a wrong-surface check; re-run oracle +
   RoboPoint.
2. Front ends: RoboPoint prompt variants; Molmo on the same 8 scenes; SAM and VLM-prompted SAM; then off-centre and
   multi-pallet scenes.
3. Counting with bounds: pack the box footprint into FREE (lower) and FREE + UNKNOWN (+ bracketed strips) (upper);
   "can't tell" when they differ.
4. Surface metric: ignore sub-box slivers in recall? (pending decision)
5. Notch fix (square element and/or extended beam-pair rule).
6. For a publication (IROS 2027-type): a real-sensor test set, VLM-only and LiDAR-only baselines, a robotics hook
   (bounds + abstention, or next-best view).

---

## Where things are
- `log/` — dated experiment entries (newest last); copy `log/_template.md` for a new one.
- `decisions.md` — assumptions and design choices, with reasons and dates.
- `scene_simulation.md` — how the scenes, images and LiDAR scans are generated.
- `lidar_backend.md` — backend method reference, parameters, failure modes.
- `related_work.md` — pointers to the literature review + papers read since.
- `camera_lidar_geometry.tex/.pdf` — primer: frames, extrinsics, intrinsics, LiDAR model, projection chain,
  calibration sensitivity, reading list (2026-11-22).
- `surface_estimation_review.tex/.pdf` — architecture review of the LiDAR backend: formulation of every step,
  derived constants, proofs (RANSAC odds, closing, beam-pair bound), evidence, assumption register (2026-11-22).
- `../star_som.py` + `../third_party/` (recognize-anything, tokenize-anything, weights, flash-attn SDPA shim) + env
  `../.venv-star` — STaR-style set-of-mark front end (2026-11-22).
- `../results/<date_time>_<name>/` — one folder per run: outputs + `command.txt` (command, cwd, code md5). The
  2026-11-19/20/21 folders were backfilled on 2026-11-21 (their `command.txt` says "RECONSTRUCTED").
- `../blender_scenes/` — all Blender datasets (`scene_sim/`; moved here from the project root on 2026-11-23):
  `pallet_scenes/` (4 single-pallet), `pallet_multi_scenes/` (20 scenes, 54 pallets), `warehouse_scenes/` (8 scenes,
  11 pallets, racks + labelled goods; log 2026-11-21), `warehouse_marked_scenes/` (4 scenes = warehouse 000–003 +
  painted floor markings, identical LiDAR; log 2026-11-22), `zone_scenes/` (6 scenes: 3 pallets under ZONE A/B/C wall
  signs, 5 with permuted sign order; log 2026-11-22), `zone4_scenes/` (24 scenes: 4 pallets under ZONE A–D, every sign
  order; log 2026-11-22). Logs, results and `command.txt` files written before the move cite the old root paths
  (e.g. `pallet_scenes/scene_000` = `blender_scenes/pallet_scenes/scene_000`). Run folders keep the
  `<dataset>/<scene>/` layout; `run_dir.find_scene` maps it back to the dataset.
- `../isaac_sim_scenes/shelf_scenes/` — 8 Isaac Sim scenes: 3×3×3-position pallet rack, empty / partial / full pallets, Nova Carter
  camera + RTX OS0 LiDAR facing the middle bay; section 10 of `scene_simulation.md`; log 2026-11-23.
- `../isaac_sim_scenes/warehouse_shelf_scenes/` — 8 Isaac Sim views of NVIDIA's warehouse racks (mixed goods),
  per-object oriented 3D boxes + bay / level geometry, `instance.npy`; `scene_simulation.md` §12; log 2026-11-23.
- `../isaac_sim_scenes/warehouse_slot_scenes/` — the same 8 warehouse scenes + a 2-digit sign on every shelf slot;
  per-slot answer "how many more pallets fit into slot NN"; 84 questions in `questions.jsonl` (19 in the main
  set; per-slot pallet orientation), review sheet `questions_review.md`; `scene_simulation.md` §12.1; log 2026-11-23.
- `../isaac_sim_scenes/rack_slot_scenes/` — 16 scenes, own racks sized to the pallets (no tight fits), slot signs;
  405 questions incl. metric ones (main set 52 count + 104 metric); `scene_simulation.md` §13; log 2026-11-23.
- `../isaac_sim_scenes/isaac_pallet_scenes/` — the 4 single-pallet scenes rebuilt in Isaac Sim from their Blender scene.json (same
  ground truth and poses; `comparison.png`; `scene_simulation.md` §11.1; log 2026-11-23).
- `../isaac_sim/` — Isaac Sim 6.2 install (own env) + scripts (`render_warehouse.py`, `sim_shelf_scenes.py`,
  `sim_pallet.py`, `sim_warehouse_shelves.py`). All Isaac datasets live in `../isaac_sim_scenes/`.

## Logging routine
1. Run the script (it creates its own run folder; or pass `--run`).
2. Same day: add `log/YYYY-MM-DD_<topic>.md` from the template — question, setup (run folder), numbers with n,
   figures with draft captions, interpretation, next.
3. Update the findings table above if a claim changes; add lasting choices to `decisions.md`.
4. Never edit old log entries' results; add a dated correction instead.

## Scripts that still write into scene folders (legacy, single-pallet format)
`sam_mask.py`, `free_surface.py` (inputs were moved to `results/2026-11-19_robopoint_sam_free_surface/`), and
`pallet_points_eval.py` (superseded by `point_landing.py`). Update them to run folders before reusing them for the
SAM front ends.

## Before this project phase
Proposal phase (2026-11-13/14): Molmo2-ER pointing on CLEVR and the "VLMs know where to look" attention analysis —
`../results/Molmo2-ER/`, `../proposal_latex/`. STaR / NaVQA exploration (2026-11-16/18) was dropped.
