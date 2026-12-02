# 2026-11-23 — Isaac Sim warehouse shelf scenes (NVIDIA warehouse, geometry ground truth)

**Question / goal:** a few warehouse shelf scenes in Isaac Sim with LiDAR point clouds, geometry ground truth and RGB
images. All Isaac datasets now go in one folder: `isaac_sim_scenes/`.

**Setup**
- Folders: `shelf_scenes/` and `isaac_pallet_scenes/` moved into `isaac_sim_scenes/`. Script defaults, docs and
  `run_dir.find_scene` were updated.
- Code: `isaac_sim/sim_warehouse_shelves.py` (new), `isaac_sim/validate_warehouse_shelves.py` (new). Full description
  in `notes/scene_simulation.md` §12.
- Command: `cd isaac_sim && env/bin/python sim_warehouse_shelves.py --n 8 --seed 0` (3 min), then
  `python3 isaac_sim/validate_warehouse_shelves.py isaac_sim_scenes/warehouse_shelf_scenes > .../validation.txt`.
- Scene: NVIDIA `warehouse_multiple_shelves.usd` as authored. Goods resting on nothing in the source are removed, then
  goods are thinned at random (p = 0.3, only those with nothing on top). The robot faces one of 16 bays squarely
  from 3–4 m.
- Development (tests in the scratchpad, not kept):
  1. The aisle check used whole-prim boxes. A wall pillar + overhead beam is one 9 m mesh spanning the aisles, so it
     blocked half the bays, while the east wall was missed. Fix: per-mesh boxes of vertices below 2 m; the target
     rack's own parts are ignored. Result: exactly the 16 expected bays.
  2. Removing goods left floating bins: the first support test needed an exact top/bottom contact. Fix: anything
     whose bottom lies inside the object's height range counts as resting on it.
  3. The bins (`small_KLT_visual_collision`) were categorised `other`. Fixed to `bin`.
  4. Shelf heights from bounding boxes were 19 cm too low underneath (end connectors) and 2.5 cm too high on top
     (lip). Fix: measured from the mesh at mid-span. Goods sit at 1.30 / 2.80 / 4.10 m; beams are 16 cm deep.
  5. The source scene itself has 15 floating bins (gaps in bin-set columns). They are now removed first and listed
     in `removed_floating_in_source`.
  6. One labelled LiDAR point was 5.4 m outside its object: a zero-range return at the sensor origin. All Isaac
     datasets had 0–5 per scan. All three scripts now drop range < 0.5 m. The points were removed from the existing
     `shelf_scenes` / `isaac_pallet_scenes` files; all were wall-labelled, so answers and per-pallet counts are
     unchanged.

**Results:** 8 scenes, targets Shelf_0 +x bays 0/2/3, Shelf_1 −x bays 2/3, Shelf_1 +x bays 0/1/3.
- 120.9k–121.6k LiDAR points per scene; 1.9k–3.7k of them on the target bay's goods.
- Checks (`isaac_sim_scenes/warehouse_shelf_scenes/validation.txt`):
  - floor z = 0.0 ± 0.2 cm;
  - LiDAR points ≤ 4.1 cm outside their own GT box (median 99th percentile 0.4–0.7 cm);
  - 0 floating goods;
  - LiDAR/image label agreement 99.2–99.6 %.
- Figures:
  - `isaac_sim_scenes/warehouse_shelf_scenes/overview.png`. Draft caption: *"Figure: the 8 robot views of NVIDIA's
    warehouse racks."*
  - `scene_XXX/preview.png`: GT 3D boxes projected into the image, LiDAR projection, instance mask, overview.

**Interpretation**
- The geometry ground truth is consistent with both sensors to within the LiDAR noise.
- Mixed goods sizes: unlike `shelf_scenes`, there is no single box-count answer. A capacity answer would need a box
  size to be chosen and packed into each level's free space (bay width × rack depth × clear height minus goods
  boxes).
- The top shelf (4.10 m) is seen from below; the 5.96 m shelf is mostly out of view.

**Next:** decide whether to add a "how many boxes of size X fit per level" answer computed from the geometry.
