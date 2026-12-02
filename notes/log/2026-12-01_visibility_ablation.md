# 2026-12-01 — Is the camera-visibility (z-buffer) test needed?

**Question:** `camera_view` hides LiDAR points that lie behind other points in the camera's view before they are
matched to the masks. Can it be dropped (keep every in-image point), relying on the 99th-percentile depth cut, RANSAC
and the plane-distance filters in `bay_cube` (upright points within 8 cm of the front plane, beam points −3 to +15 cm)?

**Setup**
- Variant: `camera_view` returns `visible = in front of the camera and inside the image`; nothing else changed.
- Evaluation: `vlm_frontend/fit_eval.py`, the three standard runs, each with the current code and with the variant:
  - true masks, `firecode_rack_scenes` + `_tight` + `_oblique` (74 questions, single scan);
  - true masks, `firecode_rack_scenes_hard_25_sweep` + `_hard_sweep` (57 questions), `ref:3d` and `sweep:3d`;
  - VLM masks (GPT picks from `results/2026-11-29_214522_vlm_reliability`), `_hard_25` + `_hard` (57 questions).
- Run folders: `results/2026-12-01_205639_fit_eval_{truth_easy_vis,truth_sweep_vis,vlm_vis}` (z-buffer) and
  `results/2026-12-01_205740_fit_eval_{truth_easy_novis,truth_sweep_novis,vlm_novis}` (no test).

**Results** (verdicts vs the true answer; cube edge error vs the true opening, inches)

| run | config | z-buffer: correct / wrong / unsure | no test: correct / wrong / unsure | edges moved > 0.25 in |
|---|---|---|---|---|
| true masks, easy (74) | 1 scan | 45 / 0 / 29 | 45 / 0 / 29 | 0 / 296 |
| true masks, sweep sets (57) | 1 scan | 8 / 0 / 49 | 8 / 0 / 49 | 4 / 228 |
| true masks, sweep sets (57) | sweep | 28 / **2** / 27 | 28 / **4** / 25 | 28 / 228 |
| VLM masks, hard (57; 15 no cube in both) | 1 scan | 8 / 0 / 34 | 8 / 0 / 34 | 6 / 168 |

- Sweep, left edge: mean error +0.38 → +0.56 in, max 0.96 → 1.67 in (cube narrower). Right edge max 0.66 → 1.22 in.
- Sweep verdict changes (4): `hard_sweep` scene_002 bay78 and scene_006 bay15 unsure → **wrong "no"** (true answer
  yes, slack +1.0 / +0.5 in); scene_005 bay66 unsure → correct yes; scene_007 bay31 yes → unsure.
- Single scan: no verdict changes; edge changes mostly < 0.25 in, but `hard_sweep` scene_007 bay74 left edge
  −0.94 → +1.42 in, and with VLM masks `hard` scene_007 left edge +2.64 → +5.15 in.
- Diagnosis (`hard_sweep` scene_002 bay 34, sweep, true masks): without the test the left upright mask gains 784
  points inside the post band (|y| < 8 cm): 599 on the upright itself (`upright_2_0`, `upright_2_3`), 114 on the
  shelf (`shelf_b2_*`), 43 floor. These are parts the camera can't see but other sweep poses can. The left edge
  (99th percentile of their x) moves 2.1 cm into the opening.

**Interpretation**
- With one scan the test barely matters: the LiDAR sits close to the camera, so few hidden points reach the masks.
- With the sweep it matters: other poses see hidden parts of the post and shelf that lie close to the front plane,
  so the plane-distance filter keeps them. Only the occlusion test removes them. The error makes the cube too narrow,
  which is the safe direction, but it still turns loads that fit with 0.5–1 in to spare into wrong "no" answers.
- A global depth cut per mask (keep the nearest x %) was not tried: depth varies along an obliquely seen beam or
  upright by up to ~1 m, so it would keep only the end nearest the camera, and it can't separate "behind the upright"
  from "farther along the beam".
- Decision: keep the z-buffer (code restored, outputs identical to before); recorded in `../decisions.md`.

**Next**
- The remaining sweep error (left edge +0.38 in mean with the z-buffer) may come from the same hidden points that
  survive the 7×7 / 10 cm test; worth a look if sweep edge accuracy becomes the bottleneck.
