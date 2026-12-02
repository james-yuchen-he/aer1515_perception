# Related work — pointers

The full literature review (2026-11-19, ~4,500 words, with venues and links) is
`reports/Placement free space literature review.md`; its source notes are in
`research_notes/Placement free space literature review/`. Headline from it: no benchmark asks "how many more fit";
placement-feasibility work (Where2Place, RoboSpatial compatibility, AnyPlace, PlaceIt3D, ...) uses RGB-D or
reconstructed scans, almost never LiDAR; industry palletizing relies on known dimensions from the warehouse system.

Add one entry per paper read after the review: citation, what it does, how it relates to this project.

---

### Lang2Lift (arXiv 2508.15427, v2 Feb 2026) — added 2026-11-21
Nguyen, Huemer, Murschitz, Glück, Vu, Kugi (AIT Austrian Institute of Technology; TU Wien). Language-guided
autonomous **forklift pallet pick-up** outdoors.
- Pipeline: command parsing → Florence-2 open-vocabulary detection → SAM-2 mask → FoundationPose 6D pose (needs a
  pallet CAD model + ZED 2i stereo depth) → symmetry disambiguation → factor-graph tracking. LiDAR only for mapping
  and ground truth.
- Segmentation on 129 real images / 387 prompts: Florence-2 "pallet" + SAM-2 mIoU 0.587 (SR@0.75 52.7%);
  GroundingDINO + SAM-2 0.531 (49.6%); Florence-2 boxes without SAM-2 SR@0.75 only 8.5%.
- **Relation:** finds *the pallet as an object* (pose for fork insertion); does **not** find the free deck surface,
  check fit, or count capacity. Useful as (a) evidence that language-guided pallet perception with foundation models
  works on real outdoor data, (b) ready baselines for the "VLM-prompted SAM" front end (GroundingDINO / Florence-2 +
  SAM-2), (c) shared failure modes: pallet–cargo boundary, dense scenes, occlusion.
- Source read via the HTML version (PDF too large to fetch); figure-only numbers not read.
