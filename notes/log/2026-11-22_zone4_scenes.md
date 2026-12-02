# 2026-11-22 — Four-zone scenes, all 24 sign orders

**Goal:** a complete, balanced test of sign reading: four pallets under ZONE A–D signs, every order of the letters,
so position and letter are fully crossed (each letter at each position 6 times).

**Setup**
- `scene_sim/sim_zones.py` generalised to 3 or 4 zones (`CFG[n]`; `--orders all3|all4`); three-zone output
  unchanged (regenerated zone_scenes/scene_001: byte-identical LiDAR).
- `python scene_sim/sim_zones.py --orders all4 --seed 21 --slot_check --out zone4_scenes` (19 min). 22/24 reached
  coverage ≥ 0.75; 019 (DACB) and 022 (DCAB) ended at 0.33 and were regenerated with their own seeds (2119, 2122).
- `zone_point_eval.py` generalised to 4 zones (positions pos1–pos4, chance 1/4, accuracy by position). While
  re-checking it found a nondeterministic tie-break (set order); fixed, correction added to
  `2026-11-22_robopoint_identify_zone.md` (one count changed, headline numbers unchanged).

**Results**
- 24 scenes, all "zones" (worst empty-slot coverage 0.78); four different answers per scene (1–8 free slots).
- Camera 4.8–5.8 m from the wall; signs 100–162 px wide in the image (median 126), letters ≈ 20 px tall.
- Scene table: `notes/scene_simulation.md` §9; overview: `zone4_scenes/overview.png` — *"The 24 four-zone scenes;
  header: sign order left to right and free slots per zone."*

**Interpretation**
- With position and letter fully crossed, a model that ignores the signs scores 1/4 in expectation for any fixed
  position rule, and the position effect seen with three zones (left targets fail) can be measured per position
  with 24 trials each.
- Signs are smaller in the image than in the three-zone scenes, so this is also a harder reading test.

**Next**
- RoboPoint "identify the pallet in zone X" (and the free-space prompt) on all 96 trials; score with
  `zone_point_eval.py`.
