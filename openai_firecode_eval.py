"""Ask an OpenAI model the NFPA 13 fire-code clearance questions and score the yes/no answers.

usage (.venv-star env, which has the openai SDK; OPENAI_API_KEY in the environment):
  .venv-star/bin/python openai_firecode_eval.py isaac_sim_scenes/firecode_rack_scenes \
      [--model gpt-6.2-astra] [--effort high] [--detail original] [--workers 6] [--no_image] [--drop_bay_size]
      [--lidar_views]

Every question in <dataset>/questions.jsonl (made by isaac_sim/sim_firecode_racks.py) is one independent Responses API
call: the question text + its scene's rgb.png, nothing else (no system prompt, no history), as in openai_slot_eval.py.
No tools are offered (tools=[], tool_choice="none": no code interpreter, no web search); every response is checked
to contain only reasoning and message items.
--lidar_views: also send the scene's lidar_depth.png and its top-down view (bev.png, the full scan; or the asked bay's
bev_bay<NN>.png if the dataset was made with make_lidar_views.py --bev shelf)
as images 2 and 3, each preceded by its scale note from lidar_views.json; "The image is" becomes "Image 1 is".
Parsing: the reply's first word if it is yes / no, else the last "yes", "no" or "cannot tell" in the reply.
Scoring: correct = parsed == ground truth; accuracy overall, per category (fits / code_trick / code_violation /
no_physical) and per ground-truth answer, plus the always-"no" baseline.
Writes results/<date_time>_openai_<model>_firecode/: command.txt, requests_and_responses.jsonl, raw/<id>.json,
transcript.md and summary.json.
"""
import argparse, base64, hashlib, json, re, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from run_dir import new_run

CATS = ["fits", "code_trick", "code_violation", "no_physical"]
BAY_SIZE = re.compile(r"Bay \d+ is \d+ in wide between the inside faces of its uprights, \d+ in deep, and has "
                      r"[\d.]+ in of clear height up to the beam above\. ")


def parse_yes_no(text):
    t = text.strip().lower()
    first = re.match(r"\W*(yes|no)\b", t)
    if first:
        return first.group(1)
    hits = re.findall(r"\b(yes|no|cannot tell|can't tell|can not tell)\b", t)
    if not hits:
        return None
    return "cannot tell" if "tell" in hits[-1] else hits[-1]


def reasoning_summary(resp):
    out = []
    for item in resp.output or []:
        if getattr(item, "type", None) == "reasoning":
            for s in getattr(item, "summary", None) or []:
                out.append(getattr(s, "text", ""))
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--model", default="gpt-6.2-astra")
    ap.add_argument("--effort", default="high", help="reasoning effort: none ... max")
    ap.add_argument("--detail", default="original", help="image detail: original (full resolution), high, low, auto")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no_image", action="store_true", help="control: send the question text only (no image)")
    ap.add_argument("--lidar_views", action="store_true",
                    help="also send lidar_depth.png and bev_bay<NN>.png with their scale notes (make_lidar_views.py)")
    ap.add_argument("--drop_bay_size", action="store_true",
                    help="remove the sentence giving the bay's width, depth and clear height from every prompt")
    a = ap.parse_args()

    from openai import OpenAI
    ds = Path(a.dataset)
    qs = [json.loads(l) for l in (ds / "questions.jsonl").read_text().splitlines() if l.strip()]
    if a.drop_bay_size:
        for q in qs:
            q["question"], n = BAY_SIZE.subn("", q["question"])
            assert n == 1, q["id"]
    if a.lidar_views:
        for q in qs:
            q["question"], n = re.subn(r"^The image is ", "Image 1 is ", q["question"])
            assert n == 1, q["id"]
    run = new_run(f"openai_{a.model}_firecode" + ("_noimage" if a.no_image else "") + ("_nobaysize" if a.drop_bay_size else "")
                  + ("_lidar" if a.lidar_views else ""),
                  [__file__, "isaac_sim/sim_firecode_racks.py", "isaac_sim/make_lidar_views.py"])
    (run / "raw").mkdir(exist_ok=True)
    client = OpenAI()
    images = {}

    def load(rel):
        if rel not in images:
            b = (ds / rel).read_bytes()
            images[rel] = dict(url="data:image/png;base64," + base64.b64encode(b).decode(),
                               info={"path": str(ds / rel), "sha256": hashlib.sha256(b).hexdigest()})
        return images[rel]

    def extra_images(q):
        """[(caption, image path relative to ds)] for --lidar_views: images 2 and 3."""
        if not a.lidar_views:
            return []
        lv = json.loads((ds / q["scene"] / "lidar_views.json").read_text())
        bev = lv["bev_full"] if "bev_full" in lv else next(b for b in lv["bev"] if b["bay"] == q["bay_number"])
        dnote = lv["lidar_depth"]["note"].replace("(pixel-aligned with rgb.png)", "(pixel-aligned with image 1)")
        return [(f"Image 2: {dnote}", f"{q['scene']}/{lv['lidar_depth']['file']}"),
                (f"Image 3: {bev['note']}", f"{q['scene']}/{bev['file']}")]

    for q in qs:
        load(q["image"])
        for _, rel in extra_images(q):
            load(rel)

    def ask(q):
        im = images[q["image"]]
        content = [{"type": "input_text", "text": q["question"]}]
        if not a.no_image:
            if a.lidar_views:
                content.append({"type": "input_text", "text": "Image 1: the robot's camera (RGB)."})
            content.append({"type": "input_image", "image_url": im["url"], "detail": a.detail})
            for cap, rel in extra_images(q):
                content += [{"type": "input_text", "text": cap},
                            {"type": "input_image", "image_url": images[rel]["url"], "detail": a.detail}]
        request = {"model": a.model, "reasoning": {"effort": a.effort, "summary": "auto"}, "store": False,
                   "tools": [], "tool_choice": "none",
                   "input": [{"role": "user", "content": content}]}
        logged = json.loads(json.dumps(request))
        for c in logged["input"][0]["content"]:
            if c["type"] == "input_image":
                c["image_url"] = "<base64 PNG of " + next(v["info"]["path"] for v in images.values()
                                                         if v["url"] == c["image_url"]) + ">"
        row = dict(id=q["id"], scene=q["scene"], bay=q["bay_number"], category=q["category"], ground_truth=q["answer"],
                   slack_in=q["slack_in"], physical_in=q["physical_in"], load_in=q["load_in"],
                   bay_width_in=q["bay_width_in"], request=logged, image=im["info"])
        t0 = time.time()
        for attempt in range(3):
            try:
                resp = client.responses.create(**request)
                kinds = sorted({getattr(it, "type", "?") for it in resp.output or []})
                assert set(kinds) <= {"reasoning", "message"}, f"unexpected output items {kinds}"
                row["output_item_types"] = kinds
                row.update(latency_s=round(time.time() - t0, 2), response_id=resp.id, status=resp.status,
                           reply=resp.output_text, reasoning_summary=reasoning_summary(resp),
                           usage=resp.usage.model_dump() if resp.usage else None)
                (run / "raw" / f"{q['id']}.json").write_text(json.dumps(resp.model_dump(), indent=1, default=str))
                row.pop("error", None)
                break
            except Exception as e:                                   # record the failure, retry twice
                row.update(latency_s=round(time.time() - t0, 2), error=f"{type(e).__name__}: {e}", reply=None)
                time.sleep(10 * (attempt + 1))
        row["parsed"] = parse_yes_no(row["reply"]) if row.get("reply") is not None else None
        row["correct"] = row["parsed"] == q["answer"]
        print(f"{q['id']:22s} {q['category']:15s} truth {q['answer']:3s} parsed {row['parsed']!s:11s} "
              f"{'OK' if row['correct'] else 'WRONG'}" + (f"  ERROR {row['error'][:120]}" if row.get("error") else ""),
              flush=True)
        return row

    with ThreadPoolExecutor(a.workers) as ex:
        rows = list(ex.map(ask, qs))

    with open(run / "requests_and_responses.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")
    md = [f"# {a.model} on {ds} ({len(rows)} questions)\n",
          f"Settings: reasoning effort `{a.effort}`, image detail `{a.detail}`, one independent call per question, "
          f"no system prompt.\n"]
    for r, q in zip(rows, qs):
        md += [f"\n## {r['id']} — bay {r['bay']}, {r['category']} (slack {r['slack_in']:+.1f} in, "
               f"physical {r['physical_in']:+.1f} in)\n",
               f"**Ground truth:** {r['ground_truth']} · **parsed:** {r['parsed']} · "
               f"**{'correct' if r['correct'] else 'wrong'}**\n",
               "**Prompt** (+ the image" + (", LiDAR depth image and BEV" if a.lidar_views else "") + "):\n",
               "```text\n" + "\n\n".join(c.get("text") or c["image_url"] for c in r["request"]["input"][0]["content"]) + "\n```\n",
               "**Response:**\n", "```text\n" + str(r.get("reply") if r.get("reply") is not None else r.get("error")) + "\n```\n"]
        if r.get("reasoning_summary"):
            md += ["**Reasoning summary:**\n", "```text\n" + r["reasoning_summary"] + "\n```\n"]
    (run / "transcript.md").write_text("\n".join(md))

    def acc(sel):
        return f"{sum(r['correct'] for r in sel)}/{len(sel)}" if sel else "0/0"
    summary = {"model": a.model, "effort": a.effort, "detail": a.detail, "dataset": str(ds), "no_image": a.no_image, "drop_bay_size": a.drop_bay_size,
               "lidar_views": a.lidar_views, "tools": "none (tools=[], tool_choice=none)",
               "accuracy": acc(rows),
               "by_category": {c: acc([r for r in rows if r["category"] == c]) for c in CATS},
               "by_ground_truth": {t: acc([r for r in rows if r["ground_truth"] == t]) for t in ("yes", "no")},
               "by_scene": {s: acc([r for r in rows if r["scene"] == s]) for s in sorted({r["scene"] for r in rows})},
               "predictions": {p: sum(1 for r in rows if r["parsed"] == p) for p in ("yes", "no", "cannot tell", None)},
               "baseline_always_no": acc([dict(correct=r["ground_truth"] == "no") for r in rows]),
               "errors": sum(1 for r in rows if r.get("error")),
               "tokens": {k: sum((r.get("usage") or {}).get(k, 0) or 0 for r in rows)
                          for k in ("input_tokens", "output_tokens")}}
    summary["predictions"] = {str(k): v for k, v in summary["predictions"].items()}
    (run / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    print(f"wrote {run}")


if __name__ == "__main__":
    main()
