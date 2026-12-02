# 2026-11-22 — RoboPoint "identify the pellet/pallet in zone X" on the six zone scenes

**Question:** with a plain identification prompt (no free-space wording), does RoboPoint pick the pallet under the
ZONE X sign?

**Setup**
- Prompts (user's wording, typo kept) "identify the pellet in zone X" and the corrected "identify the pallet in zone
  X", X = A, B, C, on `zone_scenes/scene_000–005` (signs ABC, ACB, BAC, BCA, CAB, CBA); RoboPoint's point-format
  suffix appended; greedy → `results/2026-11-22_122517_robopoint/`.
- Scored with the new `zone_point_eval.py` (each point → sign / pallet footprint / off via `point_landing.classify`;
  answer = most common target). Re-scoring the earlier free-space run with it reproduced 13/18 exactly.

**Results** (18 trials each; 12 where the sign and alphabetical order disagree)

| prompt | right pallet | alphabetical pallet | other | disagree: sign / alphabet |
|---|---|---|---|---|
| "…vacant space on the pallet in zone X…" (earlier) | 13 | 7 | 3 off pallet | 7 / 1 |
| "identify the pallet in zone X" | 13 | 8 | 1 off pallet | 7 / 2 |
| "identify the pellet in zone X" | 12 | 7 | **2 on the ZONE A sign** | 7 / 2 |

- "identify" answers spread 5–13 points over the whole pallet (box tops and deck) instead of a 3-point cluster.
- "pellet": twice (scene_001, scene_003, zone A) it pointed at **the ZONE A sign itself**, which was correct both times
  (left in 001, right in 003). Otherwise it behaves like "pallet".
- **The failures are the same trials for every prompt:** scene_002 B, scene_003 B, scene_004 C and scene_005 C fail
  in all three (plus one or two more per prompt). All four are **the left pallet, with a letter other than A**; in
  every one the model chose the middle pallet (four different sign letters there, so not a letter confusion).
  Choices of "identify the pallet": left 2, middle 8, right 7, off 1 (truth 6 / 6 / 6).
- Figures: `sheet_pellet.png`, `sheet_pallet.png` in the run folder.

**Interpretation**
- The prompt wording barely changes pallet selection: 12–13/18 for all three, same 7/12 in the disagreement cases
  (p = 0.066 vs guessing). RoboPoint reads the signs (the "pellet" answers locate the right ZONE A sign even when it is
  on the right), but its failures are systematic, not random: a left-position target with a non-A letter is pulled
  to the middle pallet. Likely a position prior (centre bias, F8) that the sign evidence does not overcome; the left
  pallet is never chosen unless the letter is A (2/2 vs 0/4).
- A typo in the object word ("pellet") can make it point at the text it can match (the sign) instead of the object.
- With 6 scenes the left-pallet effect rests on 4 trials; more scenes per order would test it.

**Next**
- More zone scenes (several per sign order, varied pallet sizes) to confirm the left-position failure.
- Molmo on the same trials.

**Correction (2026-11-22, later):** `zone_point_eval.py` broke ties between targets by Python set order, which
varies between runs. scene_003 zone B of "identify the pallet" is a 3–3 tie (middle pallet vs off); it is now
resolved deterministically (pallet / sign before "off", then first pointed at) → **middle**. Corrected row:
"identify the pallet in zone X": right 13, alphabetical **9** (was 8), off **0** (was 1), disagreement cases sign 7 /
alphabet **3** (was 2). All other numbers unchanged (checked under two hash seeds). By position of the right pallet:
left 2/6, middle 5/6, right 6/6 ("pellet": 1/6, 6/6, 5/6; free-space prompt: 2/6, 6/6, 5/6).
