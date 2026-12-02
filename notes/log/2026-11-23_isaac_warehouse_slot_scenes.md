# 2026-11-23 — Isaac Sim warehouse scenes with numbered shelf-slot signs

**Question / goal:** the same warehouse scenes with every shelf slot labelled by a visible 2-digit sign, so that one can
ask "how many more pallets can fit into shelf slot 22?".

**Setup**
- Code: `isaac_sim/sim_warehouse_shelves.py --slot_signs` (new option; without it, output is unchanged).
- Command: `cd isaac_sim && env/bin/python sim_warehouse_shelves.py --n 8 --seed 0 --slot_signs` →
  `isaac_sim_scenes/warehouse_slot_scenes/`, about 2 min. Then `validate_warehouse_shelves.py` → `validation.txt`.
- Design and answer definition: `notes/scene_simulation.md` §12.1.
- Development (tests in the scratchpad):
  1. Signs rendered solid black. A test stage rendered the texture fine, so the material was not the problem. In the
     warehouse, a texture plate, a constant-white plate and an OmniPBR plate showed only the textured ones failing.
     Cause: a bare absolute path in a stage loaded from https. Fix: `file://` URL. (Also switched the UV reader's
     `varname` to `token`, as in NVIDIA's examples.)
  2. scene_004 slot 73 looked like it had room for 2 pallets but got 1: the right gap is 1.096 m vs 1.10 m needed.
     Added `answer_margin_m` and `ambiguous` (< 10 cm) so evaluation can drop such slots.

**Results**
- 8 scenes, matched one-to-one with `warehouse_shelf_scenes` (same robot, camera, removed goods and level geometry).
- 51 slots per scene with distinct numbers; 38 readable from the robot, 3 ambiguous.
- Unambiguous answers: 0 × 15, 1 × 8, 2 × 5, 3 × 7.
- Validation: 0 floating goods, LiDAR points ≤ 4.0 cm outside own box, LiDAR/image labels agree 99.2–99.6 %.
- Figures:
  - `isaac_sim_scenes/warehouse_slot_scenes/overview.png`;
  - `scene_XXX/preview.png` (answers printed at the signs).

**Interpretation**
- Signs are readable at 3–4 m (digits ~13 cm tall, ~20–25 px). The top level's sign (4.1 m) is near the top of the
  image; the 5.96 m shelf's sign is out of view.
- 0 is the most common answer: partly filled shelves often leave gaps just under 1.1 m. Margins make the borderline
  cases explicit.

**Next:** run a VLM (Molmo / SAM + LiDAR backend) on the 35 unambiguous slot questions.
