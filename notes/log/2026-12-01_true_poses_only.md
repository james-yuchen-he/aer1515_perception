# 2026-12-01 — Scans fused at their true poses only; ICP and odometry noise removed

**Decision (user's call):** the evaluation numbers come from the standalone dataset views, fused at their true poses
(scene.json). The teleop app (`isaac_sim/teleop_rack.py`) stays, for a demo video, and now also places every keyframe
at the robot's true pose. Nothing in the project simulates odometry error or registers scans any more.

**Removed**
- `lidar_backend/scan_fusion.py`: `PlanarICP`, `perturb_pose`, `planar_delta`, `voxel_thin` and the `ICP_*` constants.
  Left: `LidarScan`, `apply`. The ICP code and its measured reach (exact up to 3 cm / 0.5 deg odometry error, 11 %
  wrong alignments at 10 cm / 2 deg, 29 % at 15 cm / 3 deg; the rack repeats, so a shifted fit can score as well as
  the right one) are in commit 3e026d92.
- `vlm_frontend/main.py`: `--pose_noise`, `--register`, `pose_error`; `load_captures(scene, sweep)` now returns the
  captures only, `load_scans(scene, sweep)` the scans only (callers updated: fit_eval, grid_viz, edge_line_eval,
  mask_points_viz, reliability_sweep). `grid_viz.py`: `--pose_noise`, `--register`, `--seed` and its pose-error summary.
- `teleop_rack.py`: the `Odometry` model, `--odom_noise`, `--odom_drift`, `--no_register`, `--seed`, the R
  (registration) and K (odometry kick) keys, the odometry / registered paths and the ICP status line. A keyframe is
  added to the map at its true pose; the map shows one path (blue). `teleop_session.npz` stores `T_world_lidar` per
  keyframe instead of true / odometry / prior / registered poses. `voxel_thin` (only used for drawing and the map)
  moved into teleop.

**Check**
- `load_captures` on 3 scenes (multi-view, sweep, single) x sweep on/off: scans bit-identical; the side views' camera
  poses differ by <= 9e-16 (the old code computed `T @ inv(T) @ T_world_cam` with zero noise).
- Backend: single-image regression unchanged (16 identical, the 20 fallback variants still raise); multi-view bay 40:
  cube bounds identical, one per-view upper estimate differs by 2e-16.
- teleop: compiles in the Isaac env; offline, `Mapper` on 4 sweep scans at their true poses gives exactly the
  dataset's world-frame scans, and `voxel_thin` matches the old one. **Not run in the sim GUI yet.**
