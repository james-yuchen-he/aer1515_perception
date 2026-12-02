"""Split a generated scene dataset into a train and a test set by scene (no scene, file or question in both).

A seeded random sample of round(test_frac * n) scenes moves to <test>, the rest to <train>. Each split gets its own
dataset-level files, rebuilt from its own scenes only: questions.jsonl, questions_review.md, overview.png,
generation.log (the run headers + its scenes' lines) and split.json (its own scene list, the split sizes, the seed). The
source folder's dataset-level files and build cache (_sign_textures) are removed with it; nothing is left behind.

    python3 isaac_sim/split_dataset.py isaac_sim_scenes/firecode_rack_views_all \\
        --train isaac_sim_scenes/firecode_rack_views_train --test isaac_sim_scenes/firecode_rack_views_test
"""
import argparse, json, re, shutil
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

DATASET_FILES = ("questions.jsonl", "questions_review.md", "overview.png", "generation.log", "split.json")


def rebuild(d: Path, scenes: list[str], log_lines: list[str], split: dict):
    """Dataset-level files of split folder d from its own scenes."""
    rows, md, ims = [], [f"# Fire-code clearance questions ({d.name})\n"], []
    for name in scenes:
        qs = json.loads((d / name / "questions.json").read_text())
        rows += qs
        md.append(f"## {name}\n\n![]({name}/preview.png)\n")
        md += [f"- **{q['id']}** ({q['category']}, slack {q['slack_in']:+.1f} in, physical {q['physical_in']:+.1f} in) "
               f"-> **{q['answer']}**  \n  {q['question']}\n" for q in qs]
        im = Image.open(d / name / "rgb.png").convert("RGB").resize((320, 240))
        ImageDraw.Draw(im).text((6, 6), name, fill=(255, 255, 0)); ims.append(im)
    (d / "questions.jsonl").write_text("".join(json.dumps(q) + "\n" for q in rows))
    (d / "questions_review.md").write_text("\n".join(md))
    nc = 6
    grid = Image.new("RGB", (320 * nc, 240 * ((len(ims) + nc - 1) // nc)))
    for k, im in enumerate(ims):
        grid.paste(im, (320 * (k % nc), 240 * (k // nc)))
    grid.save(d / "overview.png")
    keep = set(scenes)
    (d / "generation.log").write_text("".join(l for l in log_lines if l.startswith("#") or l.split(":")[0] in keep))
    (d / "split.json").write_text(json.dumps(split, indent=1))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--test_frac", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    src, dst = Path(a.src), {"train": Path(a.train), "test": Path(a.test)}
    for d in dst.values():
        if d.exists() and any(d.iterdir()):
            raise SystemExit(f"{d} exists and is not empty")
    scenes = sorted(p.name for p in src.glob("scene_*") if p.is_dir())
    missing = [s for s in scenes if not (src / s / "scene.json").exists() or not (src / s / "questions.json").exists()]
    if missing:
        raise SystemExit(f"incomplete scenes (no scene.json / questions.json): {missing}")
    n_test = int(round(a.test_frac * len(scenes)))
    rng = np.random.default_rng(a.seed)
    test = sorted(str(s) for s in rng.choice(scenes, n_test, replace=False))
    train = [s for s in scenes if s not in set(test)]
    assert not set(train) & set(test) and len(train) + len(test) == len(scenes)
    split = dict(source=src.name, seed=a.seed, test_frac=a.test_frac, n_train=len(train), n_test=len(test),
                 note="split by scene: every file of a scene (all its views) is in exactly one split")
    log_lines = (src / "generation.log").read_text().splitlines(keepends=True) if (src / "generation.log").exists() else []

    for name, lst in (("train", train), ("test", test)):
        dst[name].mkdir(parents=True, exist_ok=True)
        for s in lst:
            shutil.move(str(src / s), str(dst[name] / s))
    rows = {name: rebuild(dst[name], lst, log_lines, dict(split, split=name, scenes=lst))
            for name, lst in (("train", train), ("test", test))}

    # leakage checks: disjoint scenes, questions only of their own split's scenes, no links leaving a scene folder
    for name, lst in (("train", train), ("test", test)):
        own = set(lst)
        assert {q["scene"] for q in rows[name]} <= own, name
        assert {p.name for p in dst[name].glob("scene_*")} == own, name
        for link in (p for p in dst[name].rglob("*") if p.is_symlink()):
            target = link.resolve()
            assert target.is_relative_to(link.parent.resolve()), (link, target)
    for f in DATASET_FILES:
        (src / f).unlink(missing_ok=True)
    shutil.rmtree(src / "_sign_textures", ignore_errors=True)
    left = list(src.iterdir())
    if left:
        print(f"left in {src}: {[p.name for p in left]}")
    else:
        src.rmdir()
    for name in ("train", "test"):
        c = Counter(q["answer"] for q in rows[name])
        print(f"{name}: {len(train if name == 'train' else test)} scenes, {len(rows[name])} questions {dict(c)} -> {dst[name]}")


if __name__ == "__main__":
    main()
