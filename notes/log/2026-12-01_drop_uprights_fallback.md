# 2026-12-01 — Dropped the "uprights" fallback for a missing beam

**Question:** when no view has an upper beam (or lower bound) mask, the bay cube used the top (or foot) of the
upright masks instead (`edge_source` "uprights"). Is that still needed?

**Evidence**
- Every level in every dataset has a beam above it (1,980 / 1,980 levels), and `estimate_front_plane` already
  requires a beam. The fallback fires only when the front end drops a beam that is there (GPT may answer null).
- The uprights run the rack's full height, so their top / foot is the rack top / floor, not the bay's beam. The 3
  cases where GPT dropped a beam (`results/2026-11-30_113259_edge_line_vlm`, hard scene_000 bays 63 and 49,
  scene_003 bay 76) were 1.3–3.1 m off: upper 5.70 m vs 2.59 m true (a cube ~3 m too tall: any load passes the height
  check, a possible wrong sure "yes"); lower 0.04 m vs 2.75 / 1.35 m true (a cube spanning the levels below).

**Change** (user's call): removed `BayCubeBuilder._uprights_end`. A bound no view shows now raises
`ValueError("no view identifies the upper beam")` / `("... the lower beam or floor")`: no verdict, like a missing
upright. Callers (main.py, fit_eval, reliability_sweep, edge_line_eval, teleop_rack) already catch it.

**Check:** single-image regression (36 cases) — the 16 that did not use the fallback are bit-identical; the 20
`no_upper` / `no_lower` variants that did now raise the error. Multi-view bay 40: identical except the no-lower-bound
variant, which now raises.
