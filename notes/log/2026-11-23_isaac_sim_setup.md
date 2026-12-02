# 2026-11-23 — Isaac Sim 6.2 setup + first warehouse renders

**Question / goal:** set up NVIDIA Isaac Sim in its own folder so we can simulate warehouse scenes (more realistic
than the Blender scenes in `scene_sim/`).

**Setup**
- Install: `isaac_sim/env` (conda, Python 3.12), `isaacsim[all,extscache]==6.2.0.0` + torch 2.11.0+cu128 from pip.
  26 GB. RTX 3080 Ti 12 GB, driver 595.84 (needs ≥ 595.58), Ubuntu 22.04. See `isaac_sim/README.md`.
- Code: `isaac_sim/render_warehouse.py`: headless; opens a hosted warehouse USD; 4 cameras at 1.6 m on an ellipse
  within the floor area, aimed at the room centre; 1280×720, f = 18 mm / 36 mm aperture; RGB + distance-to-image-plane.
- Run folders: `results/2026-11-23_102554_isaac_full_warehouse/`, `results/2026-11-23_102614_isaac_warehouse_shelves/`
  (each has `command.txt` and `isaac.log`).

**Results**
- Both scenes rendered and exited with code 0, about 3 min per run. RTX lighting is good (39 ceiling RectLights in
  full_warehouse), with racks, labelled boxes, pallets and forklifts.
- full_warehouse: views 0, 2 and 3 are good. View 1 (−10, 18.5) is inside a rack (depth 0.05–0.12 m, black image).
- warehouse_shelves: all 4 views are good. View 1 has a box close in the right half (depth from 0.43 m).
- Figures: `results/2026-11-23_102554_isaac_full_warehouse/view_03_rgb.png`. Draft caption: *"Figure: Isaac Sim
  full_warehouse rendered with RTX from a 1.6 m camera."*

**Interpretation**
- Two failed test runs (deleted): whole-stage bounds include `/Navmesh` volumes (to z = −3) and outdoor geometry
  (y = −41), which put the camera under the floor or outside the walls (black images). Fixed by floor at z = 0 and
  footprint = union of `*floor*` prims.
- The hosted scenes have no pallet-specific ground truth yet (no semantic labels checked, no LiDAR).

**Next**
- To use this for the pallet pipelines: add pallets (Isaac has pallet assets), semantic labels, and an RTX LiDAR, then
  export in the same format as `warehouse_scenes/` so that `lidar_backend` can read it.
- Better camera placement (free-space check against the navmesh or depth) instead of the fixed ellipse.
