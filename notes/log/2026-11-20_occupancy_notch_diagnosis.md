# 2026-11-20 — Why the free region has a notch in the inner corner (scene_002 P1)

**Question:** in scene_002 P1 the LiDAR seems to see the whole empty slot, yet the estimated FREE region has a
diagonal notch in its inner corner next to the boxes. Why?

**Setup**
- Diagnostic script and figures: `results/2026-11-20_occupancy_notch_diagnosis/` (`notch.py`, `notch.png`,
  `notch_zoom.png`). Compared raw object cells, after closing, after hole filling, against deck hits and beam-pair
  samples.

**Results**
- 66 bare-deck cells in the notch are OCCUPIED only because of the closing; just **3 of 66** contain a deck hit or a
  beam-pair sample.
- Cause 1 — **observation gap:** the LiDAR is ~3 m away, off the pallet diagonal, so its rings cross the slot
  diagonally. Beyond the last ring that lands fully on the deck, the next beam up hits a box side, so the beam-pair
  rule doesn't fire; the corner has only isolated deck hits.
- Cause 2 — **closing chamfers inside corners:** scipy's default element iterated 4× is a diamond; a diamond can't
  fit a right-angle inside corner, so closing fills a 45° triangle (8 cm legs on a clean corner, ~15 cm here because
  side hits land 1–2 cells outside the box). OCCUPIED overrides FREE.
- Figure: `notch_zoom.png` — *"Inner corner of scene_002 P1: beam-pair fill stops at the last ring on the deck;
  orange = cells occupied only by the closing."*

**Interpretation**
- Slot is ~36 × 40 cm for a 33 × 30 cm box: a 15 cm corner triangle would make a FREE-only (lower-bound) count say
  the box does not fit → undercount by one. Inner corners next to boxes appear on every partly loaded pallet, so
  this is a systematic undercount source.

**Next** (proposed, not done): (1) square structuring element (grid is aligned with the pallet/boxes);
(2) extend the beam-pair rule to "deck hit followed by a low hit (< ~15 cm) on a box side"; (3) longer-term, fit
box-sized rectangles to object clusters instead of closing.
