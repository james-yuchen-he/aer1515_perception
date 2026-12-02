# 2026-11-22 — SAM 3 "pallet in zone B" on the zone scene

**Question:** can SAM 3 ground a zone reference ("pallet in zone B") and return only the pallet under the ZONE B sign?

**Setup**
- `python sam3_masks.py zone_scenes/scene_000 --prompts "pallet in zone B" pallet` (dl env; threshold 0.3) →
  `results/2026-11-22_115915_sam3_prompts/`. "pallet" added as the baseline. Truth: zone A = P0 (left), B = P1
  (middle), C = P2 (right).

**Results**

| prompt | masks (score → pallet) |
|---|---|
| "pallet in zone B" | 0.913 → **B**, 0.896 → C, 0.875 → A |
| "pallet" | 0.969 → A, 0.969 → C, 0.967 → B |

- With the zone prompt **all three pallets are still returned**; the masks are the same as for "pallet" (same pixels to
  within ~0.5 %, P 0.60 / R 0.99 vs free deck top). Scores drop by 0.06–0.09.
- The zone-B pallet ranks first, but by 0.017 over zone C and 0.038 over zone A. With "pallet" it ranked last.
- Figure: `results/2026-11-22_115915_sam3_prompts/zone_scenes/scene_000/sam3_pallet_in_zone_B.png`.

**Interpretation**
- Consistent with F13: SAM 3 segments the noun ("pallet") and does not apply the relational part ("in zone B") as a
  filter. At the 0.3 threshold the zone prompt gives no selection at all.
- The small score reordering in favour of B could be a weak grounding signal or noise; one scene and one prompt
  cannot tell. Control needed: "pallet in zone A" / "pallet in zone C" — does the top-ranked mask follow the letter?

**Next**
- The control prompts above; if the top-1 follows the letter reliably, top-1 selection is a usable (weak) zone
  filter; otherwise zone grounding has to come from a VLM (point at the pallet under the sign) and SAM 3 / LiDAR
  only measure.
