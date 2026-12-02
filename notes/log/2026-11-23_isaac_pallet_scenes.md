# 2026-11-23 — Single-pallet scenes ported to Isaac Sim (step 1 of porting the Blender pallet datasets)

**Question / goal:** reproduce the Blender single-pallet scenes (`pallet_scenes/`, 4 scenes) in Isaac Sim, so the
user can check them before the multi-pallet, warehouse and zone datasets are ported the same way.

**Setup**
- Code: `isaac_sim/sim_pallet.py` (new). Description in `notes/scene_simulation.md` §11.1.
- Command: `cd isaac_sim && env/bin/python sim_pallet.py` → `isaac_pallet_scenes/` (49 s for 4 scenes).
- Each scene is rebuilt from `pallet_scenes/scene_XXX/scene.json`: identical geometry, object names, box centres,
  camera pose / K and LiDAR pose. Isaac RTX rendering, flat colours, RTX Ouster OS0-128 LiDAR.
- Development (scratchpad, not kept): the first lighting (rect 3000, sun 300, dome 30) was darker and had hard sun
  shadows, mean pixel difference 22.6. Retuned to rect 6000, sun 150 at angle 5°, dome 150: difference 10.0, mean
  brightness 170 vs Blender's 165.

**Results**

| scene | answer (both) | LiDAR pts Blender | LiDAR pts Isaac | mean abs pixel diff |
|---|---|---|---|---|
| 000 | 6 | 85546 | 84976 | 9.8 |
| 001 | 6 | 87899 | 87314 | 11.6 |
| 002 | 3 | 90883 | 90095 | 10.5 |
| 003 | 2 | 87845 | 87239 | 11.5 |

- Projected ground-truth box corners land on the box corners in both renders (scene_000).
- Per-class LiDAR counts on scene_000 are within 8 % (floor 41944 / 41690, box 798 / 750, pallet 596 / 552).
- The Isaac LiDAR is smoother on flat ground: floor z spread 2.6 mm vs Blender's 5.0 mm.
- Figure: `isaac_pallet_scenes/comparison.png`. Draft caption: *"Figure: the four single-pallet scenes rendered
  in Blender (left) and rebuilt in Isaac Sim (right) from the same scene description and camera pose."*

**Interpretation**
- The port is faithful in geometry and pose. The differences are shading (no noise textures, different tone
  mapping) and the LiDAR model (vendor beam pattern, lower range noise).
- Backend results on the two versions should differ mainly through LiDAR noise and beam pattern. That makes the
  pair a small sim-to-sim robustness check.

**Next**
- User to check `isaac_pallet_scenes/`. Then port `pallet_multi_scenes/` (yawed pallets, 1–4 per scene, 4 walls,
  3 × 3 lights), followed by `warehouse_scenes/`, `warehouse_marked_scenes/`, `zone_scenes/` and `zone4_scenes/`.
