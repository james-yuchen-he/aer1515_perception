# Isaac Sim (standalone)

NVIDIA Isaac Sim **6.2.0** installed with pip in a self-contained conda env at `isaac_sim/env` (Python 3.12,
torch 2.11.0+cu128, 26 GB). Nothing else in the project depends on it, so deleting this folder removes it completely.

## Use

```bash
cd isaac_sim
env/bin/python render_warehouse.py --scene full_warehouse --views 4     # headless RGB + depth
env/bin/python render_warehouse.py --scene warehouse_shelves --gui      # same, with the Isaac Sim window
env/bin/isaacsim isaacsim.exp.full                                      # full Isaac Sim editor (GUI)
# or:  conda activate ./env   then use python / isaacsim directly
```

`render_warehouse.py` opens a warehouse scene, places a camera at `--height` (1.6 m) at `--views` points on an
ellipse within the floor area, aims each one at the room centre, and writes to `../results/<date_time>_isaac_<scene>/`:
`view_XX_rgb.png`, `view_XX_depth.npy` (metres, distance to the image plane), `view_XX_depth.png` (preview), and
`cameras.json` (pose per view, wxyz quaternion, K). Options: `--res H W`, `--floor`, `--gui`.

Scenes (`--scene`; NVIDIA's hosted assets, streamed on first use):

| name | asset |
|---|---|
| `warehouse` | `Isaac/Environments/Simple_Warehouse/warehouse.usd` |
| `warehouse_forklifts` | `.../warehouse_with_forklifts.usd` |
| `warehouse_shelves` | `.../warehouse_multiple_shelves.usd` (24 × 36 m, dense racks) |
| `full_warehouse` | `.../full_warehouse.usd` (36 × 54 m, racks, forklifts) |

## Shelf scenes (`sim_shelf_scenes.py`)

```bash
env/bin/python sim_shelf_scenes.py --n 8 --seed 0          # -> ../isaac_sim_scenes/shelf_scenes/scene_000 .. 007  (~20 s per scene)
env/bin/python sim_shelf_scenes.py --scene 3 --seed 0      # redo one scene: same layout, ground truth and poses;
#   LiDAR / RGB differ slightly (RTX sensor + render noise)
```
A pallet rack (3 bays × 3 levels × 3 pallet positions) with empty / partial / full pallets of same-size boxes. A Nova
Carter with a camera (1.0 m, 90° HFOV) and an RTX Ouster OS0-128 LiDAR (1.25 m) faces the middle bay squarely.
Output: `rgb.png`, `depth.npy`, `lidar.npy` (LiDAR frame), `lidar_labels.npy`, `scene.json` (ground truth: per-pallet
occupancy grid, capacity, free boxes; `answer_target_bay`), `overview.png`, and `preview.png`. Full description:
`../notes/scene_simulation.md` section 10.

## Blender pallet scenes ported to Isaac (`sim_pallet.py`)

```bash
env/bin/python sim_pallet.py               # ../blender_scenes/pallet_scenes/* -> ../isaac_sim_scenes/isaac_pallet_scenes/*  (~12 s/scene)
```
Rebuilds each Blender single-pallet scene from its `scene.json`: same geometry, box positions, camera and LiDAR poses,
so the ground truth is identical. Isaac RTX render + RTX Ouster OS0-128 LiDAR. Same output files, plus `depth.npy`.
`../isaac_sim_scenes/isaac_pallet_scenes/comparison.png` shows Blender vs Isaac. See `../notes/scene_simulation.md` §11.

## Warehouse shelf scenes (`sim_warehouse_shelves.py`)

```bash
env/bin/python sim_warehouse_shelves.py --n 8 --seed 0     # -> ../isaac_sim_scenes/warehouse_shelf_scenes/  (~20 s per scene)
env/bin/python sim_warehouse_shelves.py --scene 3          # redo one scene;  --p_remove 0.3 = share of goods removed
python3 validate_warehouse_shelves.py ../isaac_sim_scenes/warehouse_shelf_scenes   # checks (no Isaac needed)
```
NVIDIA's `warehouse_multiple_shelves.usd` used as authored: 3 rack rows × 4 bays, loaded with pallets, card boxes,
crates and bin sets. Goods resting on nothing in the source are removed, then each goods object is removed with
probability `--p_remove` if nothing rests on it. The same Nova Carter + camera + OS0 LiDAR faces one bay squarely from
3–4 m (16 possible bays; scene i takes the i-th of a seeded shuffle). Extra outputs: `instance.npy` (per-pixel index
into `label_names`) and, in `scene.json`, an oriented 3D box for every object in the racks (category, asset, row,
shelf level, LiDAR points, pixels) and the target bay's geometry (face plane, bay width, per level: support height,
clearance to the beam above, goods on it). See `../notes/scene_simulation.md` §12.

### Slot signs (`--slot_signs`)

```bash
env/bin/python sim_warehouse_shelves.py --n 8 --seed 0 --slot_signs    # -> ../isaac_sim_scenes/warehouse_slot_scenes/
```
The same scenes (same seed: same goods, robot and poses), plus a sign on every shelf slot (bay × level) of every aisle
face: a white plate with a black 2-digit number (random, distinct per scene) and an arrow toward its slot. "▲ NN" sits
on the beam the slot's goods rest on; floor slots get "▼ NN" hanging under the first beam. `scene.json` → `slots`
(number, geometry, goods, free length along the face, `pallets_fit_more`, `answer_margin_m`, `ambiguous`,
`sign_in_view`), plus `readable_slots` / `readable_unambiguous_slots` (number → answer) and `question_template`. Sign
textures: `<out>/_sign_textures/`. See `../notes/scene_simulation.md` §12.1.

Questions and answers for that dataset (plain python):
```bash
python3 make_slot_questions.py ../isaac_sim_scenes/warehouse_slot_scenes   # -> questions.jsonl, questions_review.md, scene_XXX/questions*.{json,png}
```

## Rack slot scenes with designed clearances (`sim_slot_racks.py`)

```bash
env/bin/python sim_slot_racks.py --n 16 --seed 0 --out ../isaac_sim_scenes/rack_slot_scenes_us   # ~20 s per scene
python3 make_slot_questions.py ../isaac_sim_scenes/rack_slot_scenes_us   # count / locate / measure_width / measure_gap / not_visible
```
Standard US rack sizes: 42 in deep frames; each bay is one of 96 in (2 pallets, long side into the rack), 108 in or
120 in (2 pallets, long side along the beam), 144 in (3 pallets, long side into). Partly filled slots leave 10.5–15 cm
free on each side of the pallets that fit, so every "how many more pallets fit" answer has a margin of at least 11 cm.
(The first dataset, `rack_slot_scenes/`, had odd widths sized around the pallets and 42.4 in depth; the standard-size
one is `rack_slot_scenes_us/`.) See `../notes/scene_simulation.md` §13.

## Notes

- LiDAR returns with range < 0.5 m (the OS0 minimum) are dropped: the RTX output contains a few zero-range
  points per scan at the sensor origin with arbitrary labels (fixed 2026-11-23; removed from the older datasets).
- Textures on a stage opened from NVIDIA's server need `file://` URLs: a bare absolute path is resolved against
  the https server and the texture silently fails (the material renders black / grey).
- The EULA is accepted through `OMNI_KIT_ACCEPT_EULA=YES` (set in the script).
- About 3 min per run, mostly app start-up and asset streaming. Later runs reuse the shader cache.
- The stage is Z-up, in metres, with the floor at z = 0. Don't compute whole-stage bounds: the `/Navmesh` volumes
  go down to z = −3 and outdoor props reach y = −41. The script uses the union of the `*floor*` prims instead.
- Camera placement is naive: a view can end up inside a rack (e.g. depth ≈ 0.05 m in
  `full_warehouse` view 1). Check `depth_m_range` in `cameras.json`.
- 12 GB VRAM is below NVIDIA's stated 16 GB minimum. These scenes at 720p ran fine.
- Isaac Sim's own agent skills and API notes are in `env/lib/python3.12/site-packages/isaacsim/skills/`
  (camera, replicator SDG, sensors such as RTX LiDAR, occupancy maps, ...).
- Reinstall: see `install.log`; the commands were
  `pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128` and
  `pip install "isaacsim[all,extscache]==6.2.0.0" --extra-index-url https://pypi.nvidia.com`.

## Fire-code clearance scenes (`sim_firecode_racks.py`)

```bash
env/bin/python sim_firecode_racks.py --n 4 --seed 0       # -> ../isaac_sim_scenes/firecode_rack_scenes/ (~20 s per scene)
python3 sim_firecode_racks.py --plan_only                 # print layouts and answers (no Isaac)
env/bin/python sim_firecode_racks.py --n 4 --seed 0 --oblique 25 40 --out ../isaac_sim_scenes/firecode_rack_scenes_oblique
#   same layouts and questions, robot views the target bay 25-40 deg off its face normal (random side)
env/bin/python sim_firecode_racks.py --n 4 --seed 0 --margin 1.5 --out ../isaac_sim_scenes/firecode_rack_scenes_tight
#   tight mode: 'yes' loads clear the code by exactly 1.5 in, 'no' loads miss it by exactly 1.5 in (still fit
#   physically); add --oblique 25 40 for the slanted view (../isaac_sim_scenes/firecode_rack_scenes_tight_oblique)
#   --oblique 50 60 -> ../isaac_sim_scenes/firecode_rack_scenes_tight_oblique55 (9 of 15 questions keep a readable sign)
```
Same room, rack kit, robot and sensors as `sim_slot_racks.py`, no signs. 42 in frames. The target (middle) bay of
scene i is 96 / 108 / 120 / 144 in. Loads are standard North American pallets (48x40, 42x42, 48x48, 40x40, 48x42,
48x45, 44x44, 36x36, 48x36), all NFPA 13 compliant: >= 6 in transverse flue between loads, >= 3 in to uprights.
Every bay (shelf opening) carries a distinct 2-digit sign on a beam face ("▲ NN" = the bay above, "▼ NN" = the
floor bay below the first beam). Questions name the bay by its number, give its exact size, and ask whether one more
load (w x d x h in) fits without violating the code; only bays whose sign is readable in the image are asked. Categories: `fits`, `code_trick` (fits physically, short of the code by 1.5–4.5 in), `code_violation` (short by
more), `no_physical`. Output: `questions.jsonl`, `questions_review.md`, per scene `questions.json` + `preview.png`.

### Hard variant (`firecode_rack_scenes_hard`)

```bash
env/bin/python sim_firecode_racks.py --n 8 --seed 0 --margins 1.0 0.5 --bulge --ask far_top --oblique 60 60 \
    --dist 4 5 --sign_scale 1.4 --yaw 2 5 --out ../isaac_sim_scenes/firecode_rack_scenes_hard
```
- `--margins 1.0 0.5`: every asked load clears / misses the code by exactly 1.0 in on the flue side (a free gap
  between two loads, or an end gap half the time: upright exactly met, flue 5 in) or exactly 0.5 in on the upright
  side (flue exactly met, 2.5 in to the upright). `margin_in` per question.
- `--bulge`: every pallet carries cargo; the cargo overhangs the pallet along the beam by 1.5–3 in into the designed
  free gap (sometimes 1–2.5 in elsewhere). Clearances are measured from the cargo, so measuring from the pallet edges
  gives the wrong answer. `cargo_overhang_in` per load, `best_gap.cargo_overhang_into_gap_in` per question.
- `--ask far_top`: the robot views the end bay farthest from it at exactly 60 deg from 4–5 m (the other bays are
  nearer the camera); questions cover that bay's 3 levels (top included) + the middle bay's top level (in practice
  never fully in view, so dropped). `--sign_scale 1.4` keeps the far signs readable.
- Designed answers are balanced by shelf level (level lv of scene i is a "yes" design iff i + lv is even), so the
  level does not predict the answer.
- `--yaw 2 5`: every load (pallet + cargo) is rotated 2–5 deg (random sign) about its centre, as in real racks.
  Clearances use the rotated load's extent along the beam (a 48 in deep load at 5 deg reaches 4 in further along
  the beam, at its back corner). `yaw_deg` per load.
- 8 scenes, 28 questions (13 yes / 15 no; floor 4/5, middle 5/5, top 4/5).
  Earlier versions: `firecode_rack_scenes_hard_v1` (random categories: floor 2 yes / 7 no, top 6 / 2) and
  `firecode_rack_scenes_hard_v2` (balanced, no rotation).
- Same scenes at 25 deg: `--oblique 25 25 --out ../isaac_sim_scenes/firecode_rack_scenes_hard_25` (the view angle has
  its own random stream, so layouts, loads, rotations, answers and camera distances are identical; 29 questions, the
  28 of the 60 deg set + one top shelf that is out of frame at 60 deg).
- Same scenes with a LiDAR sweep (`firecode_rack_scenes_hard_sweep`, `firecode_rack_scenes_hard_25_sweep`): the same
  commands plus `--sweep`. After the reference capture (identical layout, camera, questions; the image differs from
  the original by render noise, mean 0.7 / 255), the robot drives across the aimed bay from left to right on a line
  parallel to the rack face at the reference LiDAR's distance, facing +y, and stops every 0.5 m for one scan, from
  1 m before the bay's left upright to 1 m past its right one (10-12 scans). `lidar_sweep.npz`: `points` (in each
  scan's LiDAR frame), `scan`, `labels`, `T_world_lidar` (true poses); summary in `scene.json["lidar_sweep"]`.
  Sweep scans wait for two fresh scans after each move (the annotator keeps returning the last scan until a new one
  completes). Checked: every scan puts the beam front face within 0.3 mm of the reference scan.

### Keyboard teleop with the live pipeline (`teleop_rack.py`)

```bash
env/bin/python teleop_rack.py                      # scene 0 of firecode_rack_scenes_hard_sweep, opens the GUI
env/bin/python teleop_rack.py --dataset ../isaac_sim_scenes/firecode_rack_scenes_hard_25_sweep --scene 3
```
Rebuilds a dataset scene (its own generator command from `generation.log`, plus `--scene N --live`) in the GUI and
hands over to the keyboard: W/S drive, A/D turn, Shift faster, `[ ]` bay to ask about, P run the pipeline,
R registration on/off, K odometry kick, V camera, Esc save and quit (full list in the script's docstring). Each P
press (from a standstill) takes a LiDAR keyframe and the robot camera's image, registers the keyframe onto the map
(scan-to-map planar ICP), then runs SAM 3 and GPT (`vlm_frontend/frontend_server.py`, a dl-env process started by the
script, SAM 3 loaded once) and the LiDAR backend (front plane, bay cube, `occupancy_grid_3d` over all keyframes).
Docked "Pipeline" window: SAM 3 masks, GPT prompt / answer / picked masks, the 3D box drawn into the image with its
errors against the true opening, the occupancy grid next to the truth, the floor map. Viewport: map points,
before/after-ICP flash, live scan, true / odometry / registered paths, the estimated box and the true opening, the
grid. Output per press in `results/<ts>_teleop/pipeline_NN/`. Debug-draw overlays render into cameras too, so they
are cleared while the robot camera's image is taken. Checked with scripted drives (`--autodrive ... P ...`):
odometry off by up to 27 cm / 8 deg registers to within 1 mm / 0.005 deg; SAM 3 ~3 s, GPT 6-19 s, box + grid <1 s;
~55 fps on an RTX 3080 Ti while driving.

### LiDAR views for a VLM (`make_lidar_views.py`)

```bash
python3 make_lidar_views.py ../isaac_sim_scenes/firecode_rack_scenes_tight_oblique55   # plain python, ~1 min
```
Per scene: `lidar_depth.png` (LiDAR points projected into the camera, pixel-aligned with `rgb.png`, turbo
colormap clipped to 0.5–10 m, 3 x 3 px dilation, metric colorbar on the right border), `bev.png` (top-down view of the
whole, unprocessed scan: every return, coloured by height, highest point on top, robot frame, 1 m grid, camera
field-of-view wedge; ~2150 px square) and `lidar_views.json`. `--bev shelf` instead makes one height-banded
`bev_bay<NN>.png` per asked bay (the earlier version; those files are kept in `scene_XXX/bev_per_shelf/` of
`firecode_rack_scenes_tight_oblique55` and `firecode_rack_scenes_hard`) (scale notes for the prompt; the
projected LiDAR depth agrees with the rendered depth to ~4 mm median). No ground truth is drawn in the images.
