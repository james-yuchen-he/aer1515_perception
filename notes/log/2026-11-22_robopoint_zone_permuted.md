# 2026-11-22 — Does RoboPoint read the zone signs? (permuted sign orders)

**Question:** RoboPoint picked the right pallet for "the pallet in zone X" on scene_000 (log
`2026-11-22_robopoint_zone_prompt.md`), but there the signs read A, B, C left to right, so alphabetical order alone
would give the same answers. Does it read the signs?

**Setup**
- 5 new zone scenes (001–005) with every non-alphabetical sign order (ACB, BAC, BCA, CAB, CBA) + scene_000 (ABC);
  generation in `notes/scene_simulation.md` §9, `zone_scenes/overview.png`.
- `robopoint_points.py zone_scenes/scene_00{0..5}` with "Pinpoint several points within the vacant space on the
  pallet in zone X where another box could be placed." for X = A, B, C (18 trials) →
  `results/2026-11-22_121852_robopoint/` (+ `zone_eval.json`, `sheet.png`, made inline; noted in command.txt).
- Chosen pallet = the pallet footprint most of the points' camera rays hit (`point_landing.classify`); none = off
  pallet. Compared with the pallet under the sign and with the alphabetical-position pallet (A = left, ...).

**Results**
- **Right pallet (under the sign): 13/18**; alphabetical-position pallet: 7/18; off pallet: 3/18 (chance ≈ 6/18).
- The 12 trials where sign and alphabet disagree: **sign 7**, alphabet 1, another pallet 1, off pallet 3.
  P(≥ 7 of 12 | guessing among 3 pallets) = 0.066.
- By letter: A 6/6, C 4/6, B 3/6.
- The 3 off-pallet answers are in the gap between the right pallet and its neighbour, towards the image centre
  (the centre bias of F8).
- **Free space:** only 3/18 answers put all points in empty slots of the right pallet; most land on box tops or the
  deck next to them.
- Figure: `results/2026-11-22_121852_robopoint/sheet.png` — *"RoboPoint on six zone scenes with permuted signs;
  green box = pallet under the ZONE X sign."*

**Interpretation**
- RoboPoint does use the sign text, not only letter order: when they disagree it follows the sign 7 times and the
  alphabet once. But it is unreliable: 5/18 wrong overall and 4/12 in the disagreement cases, with failures drifting
  to the image centre. The evidence is suggestive, not conclusive (p = 0.066, 12 trials, one prompt, greedy decoding).
- Grounding the zone and finding free space are separate abilities here: it finds the right pallet far more often
  (13/18) than free space on it (3/18). Fits the split already used: VLM selects the pallet, SAM 3 mask + LiDAR
  measure.

**Next**
- More scenes per order (and other sign styles / positions) to tighten the estimate.
- Pipeline test: RoboPoint point → which SAM 3 "pallet" mask contains it → masks_to_surface on that mask, scored
  against the zone's pallet.
- Molmo on the same 18 trials.
