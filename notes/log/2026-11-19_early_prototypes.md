# 2026-11-19 — Early prototypes: cubes, KITTI gaps, warehouse shelves (since dropped)

Backfilled 2026-11-21 from the session transcript. The scripts and data for these were **deleted on 2026-11-20**
when the project was narrowed to pallets (see `2026-11-20_project_cleanup.md`), so these results cannot be
re-run from the current tree; they are kept here as motivation and lessons.

**Question:** can a pointing VLM (RoboPoint) propose where an object can go, and can LiDAR turn its pixels into
metric placement geometry?

**Setup**
- RoboPoint 13B (vicuna-v1.5), 4-bit, greedy decoding (`robopoint_points.py`).
- Three toy settings, each with a geometric LiDAR step:
  1. **Cubes** (numpy ray-traced, 5 scenes): three equal cubes in a row; "vacant space between the red cube and the
     blue cube"; lift pixels with LiDAR, fit support plane, free-space map, measure the free span.
  2. **KITTI frame 000008** (real data, 64-beam Velodyne): gap between two parked cars, oracle vs RoboPoint
     pointing; then "where could a car be parked".
  3. **Blender warehouse shelf** (4 scenes, OS1-128-like LiDAR): "vacant space on the middle/bottom shelf where
     another box could be placed"; count boxes that fit per gap.

**Results**
- Cubes: RoboPoint found the red–blue gap in **1 of 5** scenes; several scenes got nearly the same point
  (0.489, 0.490) ≈ image centre. When the point was in the gap, the LiDAR span matched the true gap within 2–4 cm.
- KITTI: with **oracle** pointing the measured gaps were **11.88 m vs 11.76 m** and **3.30 m vs 3.27 m** (true, from
  labelled boxes). RoboPoint identified the right car **1 of 4** times; its "vacant space" points lifted to 0.7–1.4 m
  above ground (on objects). Parking query: all 6 points landed on road 26–30 m ahead; a 4.5 × 1.8 m car (+30 cm
  clearance) fits at each, but 3–4 of 6 points were in the driving lane, not the parking row.
- Shelves, middle level: all 15 points inside a real gap; gap widths within ~3 cm; "whole shelf" count correct in
  4/4 scenes (pointed-gap-only count wrong in 1). Bottom level: RoboPoint found a fitting gap in only **2 of 4**;
  it never answers "nowhere" (full shelf → points on box tops). Horizontal positions ≈ 0.44–0.52 of the image width
  in all shelf scenes → centre bias can't be ruled out.

**Interpretation**
- The **measurement half works** (cm-level on real KITTI LiDAR and in simulation) **given correct points**; the
  bottleneck is the pointer. This motivated holding the LiDAR backend fixed and comparing front ends.
- LiDAR doubles as an **error detector** (height above the support surface flags points on objects).
- Use the point to pick the **surface**, then count everything on it with geometry, rather than trusting the
  point's exact location.
- RoboPoint shows a **centre bias** and doesn't bind colour/position words well in these synthetic scenes.

**Next** → pallets (2026-11-19 RoboPoint + SAM + free surface entry).
