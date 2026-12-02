# 2026-11-19 — Multi-pallet dataset with LiDAR-coverage control

**Question:** build a harder, more varied test set: 1–4 pallets per scene, anywhere in the image, varied viewpoints,
with most scenes giving the LiDAR a good view of the free deck.

**Setup**
- `scene_sim/sim_pallet_multi.py --n 20 --seed 1 --n_hard 4` → `pallet_multi_scenes/scene_000–019`
  (generation log: `pallet_multi_scenes/generation.log`; contact sheet: `pallet_multi_scenes/overview.png`).
- Full description of the scene model, camera, LiDAR and coverage rule: `notes/scene_simulation.md`.

**Results**
- Pallets per scene 1/2/3/4: **2/8/4/6** scenes (54 pallets). 86.6k–102.0k LiDAR points per scene.
- **good 13** (000–007, 010, 012, 015, 017, 018): every empty slot ≥ 0.75 of its 3×3 sub-cells hit by camera-visible
  LiDAR deck points. **partial 3** (011, 013, 016; all 4-pallet, far pallets hidden behind nearer boxes).
  **hard 4** (008, 009, 014, 019; camera 0.9–1.4 m high, no coverage requirement).
- Figure: `pallet_multi_scenes/overview.png` — *"The 20 multi-pallet scenes; label = difficulty."*

**Interpretation**
- The first batch mostly failed coverage: high, close cameras put the pallets in the OS0's **blind cone below −45°**
  (one scene had zero LiDAR returns on the pallet). Fix: keep good-view cameras ≳ LiDAR height away horizontally.
  This is a real hardware constraint worth a sentence in the report: a LiDAR mounted above the camera can't measure
  a surface the camera looks steeply down on.

**Next** → LiDAR backend on these scenes with oracle seeds.
