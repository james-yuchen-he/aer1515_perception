# 2026-11-23 — Plain SAM 3, prompt "shelf", one Isaac warehouse scene

**Question / goal:** what does SAM 3 return for "shelf" on a real-looking rack view?

**Setup**
- Code: `sam3_plain.py` (new; SAM 3 only, no pallet truth). Each mask is broken down by the scene's per-pixel
  instance categories.
- Command: `python sam3_plain.py isaac_sim_scenes/warehouse_shelf_scenes/scene_000 --prompt shelf` (dl env,
  threshold 0.3).
- Output: `results/2026-11-23_142917_sam3_plain_shelf/`.

**Results:** 11 masks.
- Top 3 (scores 0.76–0.78): the three shelf levels in view (1.30, 2.80 and 4.10 m), each one mask spanning the whole
  image width across all bays. 99.4–100 % of their pixels are rack beams.
- #3, #6, #7, #9, #10 (0.31–0.53): fragments of the same levels, split at an upright.
- #4, #5 (0.50–0.51): the top shelf at the image border.
- #8 (0.39): the whole rack front, beams + uprights (84 % beam, 14 % upright).
- No mask covers goods or pallets (≤ 0.3 % of any mask).

**Interpretation**
- "shelf" = the horizontal shelf levels (beams + deck), as one instance per level spanning all bays, not per bay. Masks
  are clean (≥ 95.6 % beam pixels).
- The uprights are only covered by the low-score whole-rack mask.
- Per-bay or per-level free space would need the masks split at the uprights, e.g. from the LiDAR or a separate
  "upright" prompt.

## Same scene, prompt "shelf pillar"

- Command: `python sam3_plain.py isaac_sim_scenes/warehouse_shelf_scenes/scene_000 --prompt "shelf pillar"`.
- Output: `results/2026-11-23_143335_sam3_plain_shelf_pillar/`.

**Results:** 9 masks.
- #0, #1 (0.83, 0.81): the two uprights bounding the target bay (front posts), full height in one mask each,
  stacked 3 m frames merged. 90 % / 95 % upright pixels.
- #2, #3, #7 (0.34–0.50): the rear posts / bracing of the same two upright frames.
- #4, #5 (0.42–0.44): upright pieces seen above the second shelf.
- #6, #8 (0.36, 0.32): false positives, but real pillars: the building's wall pillar (`SM_PillarPartA_9M7`, 99 %)
  behind the rack.
- No goods in any mask (≤ 0.3 %).

**Interpretation**
- "shelf pillar" finds the uprights, the vertical separators that "shelf" missed. The top two masks are exactly the
  target bay's left and right boundaries.
- "shelf" (levels) + "shelf pillar" (bay boundaries) together give the bay × level grid in the image.
- The wall pillar is the only confusion, and it scores lowest. A score cut at 0.4 removes it, but also the 0.34
  rear-post mask.
