# 2026-12-01 — LiDAR backend refactor (no behaviour change)

**Question:** can the backend be split into readable pieces without changing a single output?

**Setup**
- Code: `lidar_backend/clearance_check.py` (673 lines, steps 1–4 + helpers + constants, and 4 helpers borrowed from the
  legacy `surface_ransac.py`) split into `bay_cube.py` (steps 1–2), `occupancy.py` (3), `fit_check.py` (4),
  `camera.py` (points ↔ masks), `params.py` (constants); `clearance_check.py` keeps `check_clearance` and re-exports the
  public API, so no caller changed. `surface_ransac.py` removed from `lidar_backend/` (copy in `archive/`).
- `run_dir.new_run` now accepts a folder (hashes every `.py` in it); the front-end scripts and `teleop_rack.py` pass
  `lidar_backend/`, so `command.txt` covers every backend module.
- Check: a regression script (not kept) ran, on true masks, `camera_view`, `estimate_front_plane`, `bay_cube`, both
  grids, `fit_verdict` for the 8 standard pallets and `check_clearance`, plus ICP registration with 3 cm / 0.5° noise.
  Data: `firecode_rack_scenes_hard_25_sweep` scenes 000, 003 and `firecode_rack_scenes_tight_oblique` scenes 000, 002;
  every questioned bay, with the reference scan and with the sweep, plus variants with the upper or lower bound removed.

**Results**
- 52 cases (44 full runs, 4 expected `ValueError`s, 4 ICP runs): every array, verdict, edge source and error message
  identical before and after (exact equality). All edge sources exercised: lidar, pixels, floor, uprights.

**Interpretation**
- Pure refactor. One intended difference outside those cases: `ransac_plane` on points that are all collinear now
  raises `ValueError` (was an unhandled `TypeError`).

**Next**
- Optional: rename `SUPPORT_CLEARANCE` / `TOP_CLEARANCE` to `*_M` like the other lengths (needs caller edits).
