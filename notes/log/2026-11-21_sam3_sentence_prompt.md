# 2026-11-21 — SAM 3 with a full-sentence instruction (8 simple scenes)

**Question:** follow-up to `2026-11-21_sam3_free_surface_prompts.md`. Does a full instruction instead of a noun phrase
make SAM 3 return the free deck top? Prompt (user's): "identify horizontal surface on the pallet where one or more
box can be placed".

**Setup**
- `sam3_masks.py` unchanged since the prompt run; threshold 0.3; same 8 scenes; pixel truth as before.
- Run folder: `results/2026-11-21_152856_sam3_sentence_prompt/` (renamed from the auto name, which was the whole
  sentence; noted in `command.txt`). Per-scene npz/png, `summary.json`, `sheet.png`.

**Results**
- Union of all masks vs free deck top: **IoU 0.39** (P 0.40, R 0.96), 10.8 masks per scene, scores 0.30–0.74 —
  worse than "pallet" (IoU 0.63, 1.2 masks, score 0.96).
- What the masks are: the **top 1–2 masks (score ≥ 0.6) are the "pallet" mask again** (IoU 0.88–0.99 with the
  "pallet" union in 7/8 scenes; 0.75 in pallet_scenes/002 where it split the pallet into 4 pieces). The **lower
  masks (0.30–0.55) are boxes, box faces and single boards**: by pixels 1–98% box (median ~40%), the rest slats and
  side boards. In multi/012 the lower masks are 98% box.
- Mask pixels overall: 40% free deck top, 24% pallet side, 36% box.

**Interpretation**
- SAM 3 behaves as if the sentence were a bag of its nouns: "pallet" gives the high-confidence mask, "box" and
  "surface" give low-confidence boxes and boards. The verb, "horizontal" and "where ... can be placed" have no
  visible effect. Consistent with SAM 3 being trained on short noun phrases (SA-Co), not instructions.
- Instruction-following segmentation needs a reasoning model in front (VLM → points/box → SAM, or a
  reasoning-segmentation model such as LISA / SAM 3 Agent), which is front end 4 of the study.

**Next**
- Same as the prompt log: keep "pallet" for the SAM 3 front end; build the VLM-prompted SAM front end for free-space
  wording.
