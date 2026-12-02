# 2026-11-22 — Zone scene (three pallets under ZONE A/B/C signs)

**Question / goal:** a scene for zone-specific queries ("identify the free space on the pallet in zone B"): the model
must ground a wall sign, then the pallet below it, before the LiDAR backend measures.

**Setup**
- Code: `scene_sim/sim_zones.py` (new; reuses the warehouse room, `add_pallet`, `coverage`, `simulate_lidar`).
  Description in `notes/scene_simulation.md` §9.
- Command: `python scene_sim/sim_zones.py --n 1 --seed 11` (blender env) → `zone_scenes/scene_000/`
  (+ `generation.log`, `_sign_textures/`). Runtime 46 s.

**Results**
- 3 pallets against the back wall, signs ZONE A / B / C left to right, all in frame; camera ≈ 4.4 m from the wall.
- Answers by zone: **A: 2, B: 5, C: 4** (11 in total). Worst empty-slot LiDAR coverage 0.78 (all slots ≥ 0.78).
- Figure: `zone_scenes/scene_000/rgb.png` — *"Three partly loaded pallets under ZONE A, B and C signs."*;
  `preview.png` adds the LiDAR projection and the top-down truth.

**Interpretation**
- The signs are identical except for the letter and the answers differ per zone, so a correct zone answer requires
  reading the sign and associating it with the pallet below. Zone B has the most free space (5 slots), and zone C has
  4, close behind; an answer of 4 for zone B means the wrong pallet was used.
- The rest of the scene is deliberately simple (no racks or floor clutter), so failures can be attributed to zone
  grounding.

**Next**
- Zone prompts for the front ends (e.g. SAM 3 cannot take "pallet in zone B" as a concept; a VLM can point at it).
