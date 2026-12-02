# 2026-11-23 — Questions and ground-truth answers for the slot-sign scenes

**Question / goal:** turn `warehouse_slot_scenes` into question/answer pairs for evaluating VLMs, and have the user
review them before any model is run.

**Setup**
- Code: `isaac_sim/make_slot_questions.py` (new, plain python).
- Command: `python3 isaac_sim/make_slot_questions.py isaac_sim_scenes/warehouse_slot_scenes`.
- Output, in the dataset: `questions.jsonl`, `questions_review.md`, `scene_XXX/questions.json`,
  `scene_XXX/questions_review.png`.
- Question types and the answer rule: `notes/scene_simulation.md` §12.1.1.

**Results**
- 84 questions: 38 count, 38 locate, 8 not_visible.
- Main set: 29 count questions, answers 0 × 11, 1 × 7, 2 × 5, 3 × 6.
- Found while reviewing: neighbour-bay slots at the image edge had answers that depend on space outside the image
  (e.g. scene_004 slot 92, 62 % of its width in view). Added `slot_width_in_view` and `partly_out_of_view`, and
  excluded those 6 questions from the main set.
- Spot-checked by eye against the images:
  - scene_000: slots 63, 55, 14, 28;
  - scene_004: slots 63, 50, 73, 12, 92;
  - scene_007: slots 85, 21, 62, 64.
  All answers match the visible goods.

**Interpretation**
- 29 clean questions are enough for the go/no-go test of frontier VLMs (±~17 points on accuracy), not for the paper.
- "0" dominates because partly loaded shelves leave gaps under 1.1 m. A larger benchmark should balance answers when
  goods are generated.

**Next:** user review; then run the frontier models (`notes/` paper plan).

**Update (same day): exact pallet size.** The questions and answers assumed a nominal 1.2 × 1.0 m pallet.
- `make_slot_questions.py` now measures each scene's standard pallet from its geometry. In all 8 scenes this is
  `SM_PaletteA_01`, 1.2132 × 1.0029 × 0.2111 m (33–38 of 39–45 pallets; the rest are a scaled copy at
  1.259 × 1.059 m and `SM_PaletteA_02` at 1.248 × 0.854 m).
- The question states that exact size. Every slot answer, capacity and margin is recomputed from the free intervals
  and written back into `scene.json` (`pallet_spec`). `sim_warehouse_shelves.py` uses the same width for future runs.
- Effect: 1 of 408 slot answers changed (scene_001 slot 16, 2 → 1, not a question). No question answer or ambiguity
  flag changed. Main set still 29 (0 × 11, 1 × 7, 2 × 5, 3 × 6).
- Orientation kept as "long side into the rack". Most existing floor pallets in these scenes stand long side along the
  shelf. With that orientation all 7 empty-slot questions would become ambiguous (3 × 1.213 m + gaps fits by 3.4 cm).
- The GPT-6.2 Astra run on scene_000 (`results/2026-11-23_162425_...`) used the old 1.2 × 1.0 m wording. Its
  ground-truth answers are unchanged.

**Update 2 (same day): per-slot pallet orientation.** The user asked for each question to use the pallets' actual
orientation.
- Each slot now uses the orientation of the pallets already in it (majority). With no pallet, or a tie, it uses the
  majority of its rack row in the scene, which is "long side along" in every row.
- Of the 38 count questions: 17 have pallets in the slot, all one way (14 along, 3 into); 2 have mixed pallets
  (scene_000 slot 55: tie → row majority along; scene_003 slot 55: 2 along vs 1 into → along); 19 have no pallet.
- The question text states the orientation and the width it takes along the shelf (1.213 m along / 1.003 m into).
- Answers changed for 4 questions: scene_000 slot 28, scene_001 slot 62, scene_005 slot 62 (2 → 1 each), and
  scene_002 slot 25 (1 → 0). The GPT-6.2 Astra answer for scene_000 slot 28 (1) now matches the ground truth.
- The main set shrinks from 29 to 19 (0 × 11, 1 × 8). Every empty slot becomes ambiguous: three 1.213 m pallets
  fit the 3.873 m bay with 3.3 cm to spare. The answers 2 and 3 now exist only among the ambiguous questions.
- Open decision for the user: for slots with no pallet, use the row majority (current) or "long side into" (standard
  racking practice, empty slot = 3 with a 31 cm margin). Or loosen the 10 cm ambiguity threshold.
