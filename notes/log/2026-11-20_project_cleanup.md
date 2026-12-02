# 2026-11-20 — Project narrowed to pallets; code reorganised

Housekeeping entry (affects what can be reproduced).

- **Scope:** the project focuses on the single- and multi-pallet scenes, comparing four front ends that feed one
  LiDAR backend: (1) oracle pixel points, (2) RoboPoint / Molmo pixel proposals, (3) plain SAM segmentation,
  (4) SAM prompted by the VLM's points.
- **Deleted at the user's request:** cube, warehouse-shelf and KITTI experiments (scripts + scenes), STaR/CODa
  (CODa 31 GB, STaR repo and its Docker images, containers and build cache). Their results survive only in
  `2026-11-19_early_prototypes.md` and the earlier proposal material.
- **Layout:** scene generators in `scene_sim/`, backend in `lidar_backend/`.
- **Incident:** `scene_sim/sim_warehouse.py` (which held the Blender/LiDAR helpers the pallet sims import)
  disappeared from disk around 08:46 (not by a recorded command). It was rebuilt from the session's edit history;
  the rebuild compiled to bytecode identical to the cached `.pyc`. The shelf code was dropped and the helpers now
  live in `scene_sim/blender_common.py`. **Check:** regenerating `scene_000` of both datasets with the original seeds
  gave byte-identical `lidar.npy` and `lidar_labels.npy` → the existing datasets are reproducible from the
  current code.
- Documentation of the simulation: `notes/scene_simulation.md`.
