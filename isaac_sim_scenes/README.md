# Isaac Sim scenes

All datasets made with Isaac Sim 6.2 (`../isaac_sim/`, run with `isaac_sim/env/bin/python`). Each scene folder has
`rgb.png`, `depth.npy`, `lidar.npy` (LiDAR frame: x forward, y left, z up), `lidar_labels.npy`, `scene.json` (ground
truth, camera K / `T_world_cam` in OpenCV convention, `T_world_lidar`) and `preview.png`. LiDAR: RTX Ouster OS0-128
(128 × 1024, ±45°). Full description: `../notes/scene_simulation.md` §10–12.

| folder | generator | scenes | what |
|---|---|---|---|
| `shelf_scenes/` | `isaac_sim/sim_shelf_scenes.py` | 8 | a rack built by the script (3 bays × 3 levels) with empty / partial / full pallets of same-size boxes; answer = free box slots in the target bay |
| `isaac_pallet_scenes/` | `isaac_sim/sim_pallet.py` | 4 | the Blender single-pallet scenes (`../blender_scenes/pallet_scenes/`) rebuilt from their scene.json; identical ground truth |
| `warehouse_shelf_scenes/` | `isaac_sim/sim_warehouse_shelves.py` | 8 | NVIDIA's `warehouse_multiple_shelves` warehouse as authored (racks, pallets, boxes, bin sets), goods thinned at random; geometry ground truth for every object, plus `instance.npy` |
| `warehouse_slot_scenes/` | `isaac_sim/sim_warehouse_shelves.py --slot_signs` | 8 | the same 8 scenes as `warehouse_shelf_scenes` (same goods, robot, poses) + a 2-digit sign on every shelf slot; per-slot answer: how many more pallets fit; question set in `questions.jsonl` (review: `questions_review.md`) |
| `rack_slot_scenes/` | `isaac_sim/sim_slot_racks.py` | 16 | own racks with bays sized to the pallets (10.5–15 cm free per side when pallets fit), random goods, slot signs; every answer has a ≥ 11 cm margin; questions incl. metric ones in `questions.jsonl` |
| `code_rack_pilot/` | `isaac_sim/sim_code_racks.py` (+ `warehouse_protocol.py`) | 6 | pilot of the NFPA-13 protocol (`isaac_sim/procedural_warehouse_dataset_protocol.pdf`): catalog racks, step beams, sprinklers, 4 visual traps, PhysX settle + audit; 104 frames (sweeps + trap views) with RGB / depth / instance / LiDAR (intensity, channel); tasks 1–3 in `queries.jsonl`. Notes §14 |
| `firecode_rack_views_train/`, `firecode_rack_views_test/` | `isaac_sim/sim_firecode_racks.py --views -25 0 25` (+ `isaac_sim/split_dataset.py`) | 150 / 50 | NFPA 13 fit questions (1003 / 323) on the middle bay's 3 levels; 3 views per scene (-25°, 0°, +25° off the bay's normal, camera 3.8–4.2 m from the face), each with RGB / depth / instance / LiDAR in `view_<k>/` (reference = view 2, linked at the scene's top level); true robot / camera / LiDAR poses and the transforms between views in `scene.json["views", "view_transforms"]` and `poses.json`. One beam length per scene (96 / 102 / 108 / 120 / 132 / 144 in), beam spacing 50–62 in, rack style per scene (NVIDIA assets, recoloured assets, or built box-beam racks), 9 pallet footprints mixed, 2 pallet meshes. Split 75 / 25 by scene (seed 0); no scene in both |

Moved here from the project root on 2026-11-23. Earlier logs cite `shelf_scenes/` and `isaac_pallet_scenes/` at the root.
