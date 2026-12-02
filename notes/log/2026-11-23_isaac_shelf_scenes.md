# 2026-11-23 — Isaac Sim shelf scenes (pallet rack, empty / partial / full pallets, robot camera + LiDAR)

**Question / goal:** a dataset for developing "how many more boxes fit on the shelf?" algorithms. It needs:
- shelves with pallets on them, some empty, some full, some partly filled, with same-size boxes;
- a mobile robot with camera + LiDAR facing the shelf squarely;
- RGB + LiDAR captured with the shelf in good LiDAR view.

**Setup**
- Code: `isaac_sim/sim_shelf_scenes.py` (new). Full description in `notes/scene_simulation.md` §10.
- Command: `cd isaac_sim && env/bin/python sim_shelf_scenes.py --n 8 --seed 0` → `shelf_scenes/`
  (`generation.log`, `overview.png`), about 2 min 45 s for 8 scenes.
- Scene: NVIDIA warehouse room. Rack: 3 bays × 3 pallet levels × 3 positions, built from the Isaac rack kit. Boxes:
  one size per scene, on an nx × ny × nz grid on `SM_PaletteA` pallets. Robot: Nova Carter facing the middle (target)
  bay squarely from 3.2–4.2 m. Camera: 1.0 m, 90° HFOV, 1280 × 960, pitched up 12°. LiDAR: RTX Ouster OS0-128,
  25 cm above the camera.
- Development (test outputs in the scratchpad, not kept):
  1. The asset's own `xformOp:scale` (double) clashed with ours. Fix: reference every asset under a fresh parent Xform.
  2. The first ground-truth grid was mirrored against the image (rack +x points left as seen from the aisle). Fix:
     bays, slots and `ix` are now numbered left → right as seen by the robot. Checked against the image, position by
     position, on scene_000.
  3. Multi-scene runs failed after scene 0: the StableIdMap does not add prims created later. Fix: one process
     per scene, with seed `[seed, i]`.
  4. The first box-size range (w 0.30–0.58, h 0.22–0.38) gave mostly 2×2×2 grids. Widened to w 0.25–0.60,
     d 0.25–0.50, h 0.18–0.40.
- Validation on the scene_000 test: LiDAR floor returns at z = 0 ± 1 cm (world frame). Points labelled as a box lie
  ≤ 1.7 cm outside that box's ground-truth extent (133 boxes hit). This confirms the LiDAR pose, the spherical →
  Cartesian conversion and the labels.

**Results**

States in the target bay are listed per level (floor / 1.40 m / 2.80 m), left → right: e = empty, p = partial,
f = full, n = no pallet.

| scene | box w × d × h (m) | grid | LiDAR–face (m) | states | boxes in target bay | answer (per level) | LiDAR pts per target pallet | LiDAR pts |
|---|---|---|---|---|---|---|---|---|
| 000 | 0.47 × 0.32 × 0.19 | 2×3×3 | 3.23 | epf / pfp / ppf | 115 | 47 (19/13/15) | 494–1013 | 120620 |
| 001 | 0.56 × 0.39 × 0.36 | 2×2×2 | 3.81 | pee / epp / ppf | 26 | 46 (21/17/8) | 211–743 | 120606 |
| 002 | 0.28 × 0.35 × 0.31 | 4×2×2 | 3.92 | eep / ppn / fep | 41 | 87 (36/23/28) | 236–806 | 120619 |
| 003 | 0.56 × 0.47 × 0.25 | 2×2×2 | 3.82 | epp / pfe / pne | 25 | 39 (18/9/12) | 200–765 | 120601 |
| 004 | 0.56 × 0.31 × 0.27 | 2×3×2 | 3.48 | een / npf / pfe | 43 | 41 (24/4/13) | 222–901 | 120650 |
| 005 | 0.38 × 0.39 × 0.27 | 3×2×2 | 3.48 | pee / pep / pfe | 34 | 74 (31/25/18) | 225–773 | 120598 |
| 006 | 0.39 × 0.30 × 0.34 | 2×3×2 | 3.47 | pef / pfn / eef | 47 | 49 (17/8/24) | 235–917 | 120571 |
| 007 | 0.26 × 0.44 × 0.36 | 4×2×2 | 3.61 | enf / fpe / ppf | 58 | 70 (16/25/29) | 232–988 | 120567 |

- Totals: 72 target positions: 7 no pallet, 22 empty, 29 partial, 14 full. LiDAR opening coverage is 1.00 for all
  72, and all 72 openings are inside the image.
- Figures:
  - `shelf_scenes/overview.png`. Draft caption: *"Figure: the 8 Isaac Sim shelf scenes from the robot camera;
    the middle bay is the target."*
  - `shelf_scenes/scene_000/preview.png`. Draft caption: *"Figure: scene_000: camera image, LiDAR projected into
    the camera, third-person view, and the ground-truth fill of all 27 rack positions."*

**Interpretation**
- Every target opening is fully crossed by LiDAR beams, and each target pallet gets about 200–1000 returns. The
  "good LiDAR view" requirement holds.
- The top level (deck 3.01 m) is seen from below by both sensors. In scene_002, b1_l2_s2 has 4 back-row boxes
  that show as only a thin strip over the pallet's front edge. Full front columns also hide the back rows. Exact
  counts are therefore not always recoverable from one view. Expect the error to concentrate on level 2 and on
  partial pallets.
- The RTX LiDAR is not an exact ray cast. The Blender scenes' backend tolerances (e.g. 1 cm noise) may need
  re-checking on this data.

**Next**
- Run `lidar_backend` on `shelf_scenes`. It needs a shelf-aware variant: free volume per pallet = (pallet footprint
  × clearance) minus occupied voxels, then divide by the box size.
- Possible extra difficulty: a second viewpoint or a higher mast for the top level, rack-face yaw ≠ 0, more clutter.
