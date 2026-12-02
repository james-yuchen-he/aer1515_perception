# 2026-11-22 — STaR-style set-of-mark prompting + GPT-4o: "identify the pallet in zone A" (4-zone scenes)

**Question:** with STaR's perception front end (Tag2Text → Grounding DINO → TAP) drawing numbered contours on the
image, can GPT-4o pick the pallet under the ZONE A sign? Does it read the signs or use the letter order?

**Setup**
- Data: `zone4_scenes/` (all 24 orders of A–D), zone A only (A is at each of the 4 positions 6 times).
- Code: `star_som.py` (new), env `.venv-star` (dl + transformers 4.57.1, timm 1.0.31; third-party code in
  `third_party/`). Follows STaR `amg_class.py generate` / `utils.py load_models`:
  - Tag2Text swin_b (`tag2text_swin_14m`, tags 3012–3428 deleted, threshold 0.68) → tags; STaR's add / remove class
    lists applied;
  - Grounding DINO SwinT-OGC (HF port `IDEA-Research/grounding-dino-tiny`), box / text threshold 0.25, NMS 0.5;
  - TAP `tap_vit_l_v1_0` + `merged_2560` concepts: box prompt → mask, concept, caption;
  - STaR's `prepare_labeled_contours`: coloured contour per mask, number 1..N on a 22×15 filled tag at the box centre.
- GPT-4o (`gpt-4o` → `gpt-4o-2024-08-06`), temperature 0, image detail high, JSON reply. Prompt = STaR's set-of-mark
  sentence + task: *"Objects in the image are outlined with contours in different colors, and each has a corresponding
  numerical label in the same color representing its identifier. Task: identify the pallet in zone A. Answer with the
  numerical label of that object."* Annotated image only (no captions, no original image).
- Differences from STaR:
  - HF Grounding DINO instead of the original repo (same weights);
  - TAP gets the BGR image it expects (STaR passes RGB);
  - flash-attn replaced by an SDPA shim, checked against full causal attention and a complex-number RoPE reference
    (max error 2e-7);
  - two compatibility patches in recognize-anything (`bert.py` imports, `GenerationMixin`);
  - STaR's `version.py` workaround for tokenize-anything.
- Run folder: `results/2026-11-22_173610_star_som/`.
  - Per scene: `annotated.png`, `marks.json` (tags, classes, per mark: class, box, concept, caption, target),
    `masks.npz`, `gpt_A.json`.
  - Per run: `star_som_eval.json`, `sheet.png`.
- Cost and speed: 24 calls, 20.0k prompt + 0.65k completion tokens. Perception 0.7–1.0 s per image at 5.3 GB GPU.

**Scoring**
- **Strict rule (fixed before the GPT run):** a mark = pallet / sign when the box around its mask has IoU ≥ 0.5
  with that pallet's (deck + load) or sign's projected image box.
- **Revised after inspecting the failures:** additionally, a mask ≥ 80 % inside a pallet's box counts as that pallet
  if Grounding DINO labelled it "pallet", otherwise as a "box on" that pallet.
- **What the revision changed:** only scene_002. There, mark 12 is the zone-A pallet's base without its boxes, which
  fails the IoU test against the deck + load box.

**Results** (n = 24)

| | count |
|---|---|
| picks the zone-A pallet (revised / strict) | **16** / 15 (P(≥16 \| guessing 1/4) = 2e-5) |
| picks the zone-A pallet or a box on it | 18 |
| zone-A pallet had a pallet mark at all | 21 |
| correct when it had one | 16/21 |
| picks the leftmost pallet when A is not leftmost | **0/18** (no letter-order prior) |
| by position of the zone-A pallet | pos1 5/6, pos2 4/6, pos3 5/6, pos4 2/6 |

- Perception:
  - Tag2Text tags `pallet`, `box` and `crate` on every image. `sign` appears in only 8/24, but STaR's add_classes
    contain "sign".
  - Signs: 94/96 got a mark with IoU ≥ 0.5 (0.92–0.96). In scene_007, 2 of its 4 sign-class marks fall below
    IoU 0.5.
  - Pallets: 83/96 got a mark under the strict rule. With the revised rule, every zone-A target except 3 had one.
- Extra marks: boxes; whole-row groups ("art", "a row of white boxes"); floor ("pavement") and wall masks.
  8–19 marks per image.
- Failures (8):
  - **No pallet mark on the target (3):**
    - scene_005: chose a box on the zone-A pallet;
    - scene_021: chose the floor;
    - scene_023: chose the neighbouring pallet (pos3).
  - **Chose the ZONE A sign itself (2):** scenes 007 and 011.
  - **Chose a large mask whose contour runs along the zone-A pallet (2):**
    - scene_006: "row of boxes" group;
    - scene_010: floor. The pink floor contour hugs the pallet's bottom edge, while the pallet's own label 9 sits small
      between its boxes. GPT-4o: "outlined in pink with the label 5".
  - **Chose a box on the right pallet when a pallet mark existed (1):** scene_015.
- Figure: `results/2026-11-22_173610_star_som/sheet.png`. Draft caption: *"Figure: set-of-mark annotation (Tag2Text →
  Grounding DINO → TAP, STaR's contour style) and GPT-4o's choice for 'identify the pallet in zone A' on the 24
  four-zone scenes; green dashed = pallet under the ZONE A sign, red = chosen mark."*

**Interpretation**
- GPT-4o reads the signs: right in 16/24 against 1/4 chance, and it never falls back to "A = leftmost". This differs
  from RoboPoint on the 3-zone scenes, whose misses drifted to the middle pallet (F15). That comparison is indicative
  only: different scenes and zones, and RoboPoint has not been run on `zone4_scenes`.
- The remaining errors are mostly about **the marks, not the reasoning**:
  - 3 targets have no pallet mark at all;
  - 4 answers pick a mark whose contour or label is ambiguous (the sign, floor or group contours wrapped around the
    pallet; labels at box centres landing on boxes).
  - Only scene_023 is a clear wrong-pallet choice, and there the right pallet had no mark.
- The rightmost position is weakest (2/6). Two of its four misses had no mark on the target (021, 023).
- For the pipeline:
  - the mark gives a mask directly, so set-of-mark selection plugs into masks_to_surface as the pallet seed;
  - the background masks (floor, wall, groups) should be dropped before marking. STaR keeps them because it needs them
    for mapping.

**Next**
- Same run for zones B–D (72 more calls), which gives all 96 trials, comparable to the RoboPoint 4-zone run.
- RoboPoint "identify the pallet in zone X" on `zone4_scenes` (zone_point_eval.py) for a like-for-like comparison.
- Ablations:
  - drop floor / wall / group masks;
  - label placement (label inside the mask instead of at the box centre);
  - add the TAP captions as text (STaR's retrieval-style context).
- Chosen mark → masks_to_surface → free-slot count for the zone (end-to-end zone question).
