# 2026-12-02 — Floor plane fitted to all floor-mask points

**Question:** `floor_height` fitted the floor plane only to the floor-mask LiDAR points near the opening
(`FLOOR_REGION_M` = 1.5 m beyond each upright and in front of the rack, up to `BAY_DEPTH_M` behind it), falling back to
all of them if too few. If the warehouse floor is flat, does that restriction matter?

**Setup**
- Change (user's call, floor assumed flat): `floor_height` now runs RANSAC on every LiDAR point on the floor mask;
  `FLOOR_REGION_M` removed from `params.py`. Tilt check (`FLOOR_MAX_TILT_DEG`) and evaluation at the front centre of the
  opening unchanged.
- Data / command: same as `results/2026-12-01_211745_fit_eval_truth_sweep_paired` (hard_25_sweep + hard_sweep, truth
  masks, configs ref:3d, sweep:3d; 57 questions).
- Run folder: `results/2026-12-02_071901_fit_eval_truth_sweep_paired_floor_all/`.

**Results**
- `summary.md` identical to the previous run: no verdict changed in any config.
- Only the 16 floor-level bays differ (18 questions), and only in the lower bound: |bottom edge error| mean
  0.067 → 0.087 in, max 0.20 → 0.26 in; height room changes by ≤ 7 mm.

**Interpretation**
- The simulated floor is flat, so the region only changed which points RANSAC sampled; the differences are RANSAC
  noise at the sub-centimetre level, far below the 0.5 in slack steps.

**Next**
- On real data a sloped or uneven floor would bias the bound; revisit (re-add a local region) if real scans show it.
