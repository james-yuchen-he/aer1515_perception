# 2026-11-21 — Can SAM 3 segment only the horizontal free deck top from text? (7 prompts, 8 simple scenes)

**Question:** "pallet" gives the whole pallet body (deck + side faces). Is there a text prompt that makes SAM 3
return only the free, horizontal deck top?

**Setup**
- `sam3_masks.py` extended: several prompts per run (`--prompts`), and a **pixel ground truth** from scene.json
  (`pixel_truth`: each pixel's camera ray cast against the true boxes and pallet bodies → free deck top / pallet side
  / box / floor; slat gaps and block openings ignored; checked visually on 3 scenes). The union of a prompt's masks
  is scored against the free-deck-top pixels: precision, recall, IoU, and what the mask pixels are.
- Prompts: "pallet", "pallet deck", "pallet top", "empty pallet surface", "empty space on pallet", "wooden slats",
  "horizontal surface". Threshold 0.3 (unchanged). Same 8 scenes.
- Run folder: `results/2026-11-21_152407_sam3_prompts/` (per-scene `sam3_<prompt>.npz/png`, `summary.json`,
  `sheet.png` = scenes × prompts grid).

**Results** (mean over 8 scenes; union of masks vs camera-visible free deck top)

| prompt | IoU | P | R | mask pixels are: deck top / side / box / floor | masks per scene | top score |
|---|---|---|---|---|---|---|
| pallet | 0.63 | 0.64 | 0.98 | 0.64 / 0.36 / 0.00 / 0.00 | 1.2 | 0.96 |
| pallet deck | 0.63 | 0.64 | 0.98 | 0.64 / 0.36 / 0.00 / 0.00 | 1.2 | 0.90 |
| empty pallet surface | 0.63 | 0.64 | 0.97 | 0.64 / 0.36 / 0.00 / 0.00 | 7.5 | 0.65 |
| wooden slats | 0.63 | 0.64 | 0.98 | 0.64 / 0.35 / 0.00 / 0.00 | 12.0 | 0.70 |
| pallet top | 0.52 | 0.62 | 0.71 | 0.71 / 0.18 / 0.11 / 0.00 | 3.0 | 0.34 |
| empty space on pallet | 0.36 | 0.37 | 0.68 | 0.37 / 0.44 / 0.19 / 0.00 | 6.8 | 0.69 |
| horizontal surface | 0.04 | 0.04 | 0.92 | 0.03 / 0.01 / 0.03 / 0.93 | 21.8 | 0.72 |

- **No prompt isolates the deck top.** The four best prompts give the same union, the whole visible pallet body:
  recall ~0.98, precision 0.64 (about a third of the mask is the side faces). They differ only in how the body is
  split: one mask ("pallet", "pallet deck") vs per-slat / per-board pieces ("empty pallet surface", "wooden slats"),
  where top boards and side boards are mixed in the same instances.
- "pallet top": low confidence (0.34), nothing in 1 scene, and picks box tops in others (11% box pixels).
- "empty space on pallet": picks box tops and side faces (multi/006, multi/012: 0% deck). The word "empty" is not
  understood as "unoccupied".
- "horizontal surface": the floor and walls (93%), plus box tops: a geometric attribute, not an object category.
- Figure: `sheet.png` — *"SAM 3 masks for seven text prompts (columns) on eight scenes (rows); yellow = true
  camera-visible free deck top. No prompt separates the horizontal deck top from the pallet's side faces."*

**Interpretation**
- SAM 3 segments **concepts (noun phrases → object instances)**, not geometric or relational attributes ("horizontal",
  "empty", "on"). The deck top is not a separate object part in its vocabulary; "pallet" is.
- So the split "horizontal free deck vs pallet sides vs box tops" has to come from geometry. That is what the LiDAR
  plane fit already does with the "pallet" mask (F12: right surface on 10/10 pallets with 36% side pixels in the
  mask). The front end only needs to find the pallet and exclude the boxes, which "pallet" does reliably.
- Caveat: 8 simple renders; the slat pattern makes "wooden slats" over-segment; real pallets may differ.

**Next**
- If an image-space free-deck mask is wanted (e.g. for the VLM-prompted SAM front end): pallet mask ∩ pixels whose
  LiDAR points lie on the fitted deck plane, or SAM 3 / SAM point prompts placed on the deck by a VLM.
- Keep "pallet" as the SAM 3 front-end prompt; scale up to the 20 multi-pallet scenes.
