# 2026-11-23 — Rack slot scenes with designed clearances (no ambiguous answers) + metric questions

**Question / goal:** the user wants "when pallets fit, 10–15 cm free on each side", so that no answer is ambiguous.
The paper's claim is that VLMs perceive semantics but not metric sizes, so the frontier models' metric accuracy must
be evaluated.

**Setup**
- Code:
  - `isaac_sim/sim_slot_racks.py` (new);
  - `isaac_sim/make_slot_questions.py` (designed orientation; new `measure_width` / `measure_gap` questions);
  - `openai_slot_eval.py` (scores metric answers by relative error).
- Commands:
  - `cd isaac_sim && env/bin/python sim_slot_racks.py --n 16 --seed 0` (2.7 min);
  - `python3 isaac_sim/make_slot_questions.py isaac_sim_scenes/rack_slot_scenes`;
  - `python3 isaac_sim/validate_warehouse_shelves.py isaac_sim_scenes/rack_slot_scenes`.
- Design in `notes/scene_simulation.md` §13. NVIDIA's own racks could not meet the rule: their bays are a fixed
  3.873 m, which leaves 5.9 cm per side for 3 pallets along and 21.6 cm into. So the racks are built per bay, with the
  width sized to the pallets.

**Results**
- 16 scenes, 144 slots; every built slot matches its plan; min margin 0.110 m.
- Questions: 100 count (main set 52: 0 × 18, 1 × 13, 2 × 16, 3 × 5), 100 locate, 200 metric, 5 not_visible. No
  ambiguous questions; the exclusions are neighbour slots cut by the image edge.
- Validation: 0 floating goods; LiDAR points ≤ 1.5 cm outside their box; label agreement 99.3–99.6 %.

**Interpretation**
- Count errors on this set can no longer come from centimetre-level ground-truth effects. A wrong answer needs a
  ≥ 11 cm misjudgement of a free stretch.
- `measure_width` (2.3–4.2 m) and `measure_gap` (0.13–4.2 m) give a direct metric score per model, separate from
  the count, which is the paper's central measurement.
- Only 4 neighbour slots are in the main set. Moving the robot back (e.g. 4–5.5 m) would bring whole neighbour
  bays into view, at the cost of smaller sign digits.

**Next:** run GPT-6.2 Astra and the other frontier models on the main set: count, locate and metric questions.
