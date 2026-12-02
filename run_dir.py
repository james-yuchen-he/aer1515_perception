"""Give each experiment run its own folder under results/, so outputs are never overwritten and every number can be
traced to the command and code that produced it.

    run = new_run("surface_fscore", [__file__, "lidar_backend/"])
        -> results/2026-11-21_143005_surface_fscore/  with command.txt (time, cwd, command line, md5 of the code files)
    scene_out(run, "blender_scenes/pallet_multi_scenes/scene_002")
        -> results/2026-11-21_143005_surface_fscore/pallet_multi_scenes/scene_002/  (created) for per-scene outputs
    find_scene("pallet_multi_scenes", "scene_002")
        -> <project>/blender_scenes/pallet_multi_scenes/scene_002  (the way back from a run folder to the dataset)
"""
import hashlib, os, sys, time
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
DATASET_DIRS = [RESULTS.parent, RESULTS.parent / "blender_scenes", RESULTS.parent / "isaac_sim_scenes"]   # where <dataset>/ folders live


def new_run(name, code_files=(), run=None):
    """Create the run folder (or use `run` if given, e.g. from --run) and write command.txt. Returns its path.

    code_files: the code the run depends on; a folder stands for every .py file in it (e.g. lidar_backend/)."""
    run = Path(run) if run else RESULTS / f"{time.strftime('%Y-%m-%d_%H%M%S')}_{name}"
    run.mkdir(parents=True, exist_ok=True)
    lines = [f"time:    {time.strftime('%Y-%m-%d %H:%M:%S')}", f"cwd:     {os.getcwd()}",
             f"command: {Path(sys.executable).name} {' '.join(sys.argv)}", "code (md5):"]
    files = [Path(f).resolve() for f in code_files]
    files = [p for f in files for p in (sorted(f.glob("*.py")) if f.is_dir() else [f])]
    for f in files:
        lines.append(f"  {hashlib.md5(f.read_bytes()).hexdigest()}  {f.relative_to(RESULTS.parent)}")
    (run / "command.txt").write_text("\n".join(lines) + "\n")
    print(f"run folder: {run}")
    return run


def scene_out(run, scene_dir):
    """Per-scene output folder inside the run: <run>/<dataset>/<scene>/ (created)."""
    out = Path(run).joinpath(*Path(scene_dir).resolve().parts[-2:])
    out.mkdir(parents=True, exist_ok=True)
    return out


def find_scene(dataset, scene):
    """Project path of <dataset>/<scene>: searched in the project root, blender_scenes/, isaac_sim_scenes/."""
    for base in DATASET_DIRS:
        if (base / dataset / scene).is_dir():
            return base / dataset / scene
    raise FileNotFoundError(f"{dataset}/{scene} not found in " + ", ".join(str(b) for b in DATASET_DIRS))
