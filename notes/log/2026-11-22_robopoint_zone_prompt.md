# 2026-11-22 — RoboPoint zone prompts on the zone scene

**Question:** can RoboPoint resolve a zone reference ("the pallet in zone B") and point at that pallet's free space?

**Setup**
- `robopoint_points.py zone_scenes/scene_000` (robopoint env, 13B 4-bit, greedy) with six instructions →
  `results/2026-11-22_120214_robopoint/` (+ `sheet.png`). For each zone X ∈ {A, B, C}:
  - short: "Pinpoint several points within the vacant space on the pallet in zone X where another box could be placed."
  - sign: "Pinpoint several points within the vacant space on the pallet located below the 'ZONE X' sign on the wall,
    where another box could be placed."
- Points judged with `point_landing.classify` (camera ray against the true scene) + which pallet footprint the hit lies
  in. Truth: A = left (2 free), B = middle (5 free), C = right (4 free).

**Results**

| zone | short prompt | sign prompt |
|---|---|---|
| A | 3/3 on pallet **A**, but on its **boxes** | 4/4 on the floor, between A and B |
| B | 3/3 in an **empty slot of B** | 4/4 on the floor in front of B |
| C | 3/3 in an **empty slot of C** | 4 on pallet **B** (3 in empty slots) |

- Short prompt: right pallet in 3/3 zones; free space in 2/3 (zone A's points hit the boxes, near the edge of its
  2 empty front slots). One cluster of 3–4 points per answer, as before (F6).
- Sign prompt: wrong in 3/3; the points drift around the bottom centre of the image regardless of the letter.

**Interpretation**
- The short form looks like correct zone grounding, but this scene cannot separate *reading the sign* from a
  **letter-order prior** (A, B, C = left, middle, right is also the alphabetical reading order). Control needed: a
  scene with the signs in a non-alphabetical order (e.g. C, A, B).
- The longer, more explicit instruction breaks RoboPoint completely: it is fine-tuned on short templated
  instructions and does not handle the relational clause. Prompt wording matters more than the content.
- One cluster per answer (3 points) covers a small patch: as a backend seed it gives the small-patch tilt problem
  (F10). Enough to select the pallet; the mask / LiDAR stage should do the measuring.

**Next**
- Zone scene with a permuted sign order (sim_zones option) to test sign reading vs letter order.
- Feed the zone-B points to the backend (directly, or as a SAM prompt) to measure B's free space.
