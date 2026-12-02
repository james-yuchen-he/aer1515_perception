"""VLM front end as a long-running service for the live Isaac Sim teleop (isaac_sim/teleop_rack.py).

The front end needs the dl conda env (SAM 3 in torch, the OpenAI client); Isaac Sim runs its own Python. This
server runs in the dl env, loads SAM 3 once, and answers requests over a localhost TCP connection, one JSON object
per line:

    python vlm_frontend/frontend_server.py --port_file <run>/frontend.port     (started by teleop_rack.py)

It listens on 127.0.0.1 on a free port, writes the port number to --port_file, and serves one client.

Request (client -> server):
    {"id": 3, "rgb": ".../rgb.png", "bay": "37", "out": ".../pipeline_03", "model": "gpt-6.1-terra",
     "effort": "high", "detail": "original"}
Events (server -> client), in order; each carries the request id ("ready" carries none):
    ready        SAM 3 is loaded (sent once, after the client connects)
    sam          annotated.png and masks.npz written to `out`; parts [{tag, cls, score}], sec
    gpt_request  the prompt text sent with the annotated image, model
    gpt          answer {left_upright, right_upright, upper_beam, lower_beam}, text, per-field mean token
                 log-probabilities, sec; gpt_request.json / gpt_response.json written to `out`
    error        stage ("sam" or "gpt"), message: the request ends here
The steps are main.py's: segment_parts, annotate, ask_vlm (same prompts, schema and model).
"""
import argparse, json, math, socket, sys, time, traceback
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import main as fe                                                    # noqa: E402

FIELDS = ("left_upright", "right_upright", "upper_beam", "lower_beam")


def serve(conn: socket.socket):
    f = conn.makefile("rw", encoding="utf-8")

    def send(**msg):
        f.write(json.dumps(msg) + "\n")
        f.flush()

    t0 = time.time()
    fe.load_sam3()
    send(event="ready", sec=round(time.time() - t0, 1))
    for line in f:
        req = json.loads(line)
        rid, out = req["id"], Path(req["out"])
        out.mkdir(parents=True, exist_ok=True)
        stage = "sam"
        try:
            t0 = time.time()
            rgb = np.array(Image.open(req["rgb"]).convert("RGB"))
            parts = fe.segment_parts(rgb)
            annotated = fe.annotate(rgb, parts)
            Image.fromarray(annotated).save(out / "annotated.png")
            np.savez_compressed(out / "masks.npz", masks=np.array([p["mask"] for p in parts]).reshape(-1, *rgb.shape[:2]),
                                tags=[p["tag"] for p in parts], classes=[p["cls"] for p in parts],
                                scores=[p["score"] for p in parts])
            send(id=rid, event="sam", annotated=str(out / "annotated.png"), masks=str(out / "masks.npz"),
                 parts=[{"tag": p["tag"], "cls": p["cls"], "score": round(p["score"], 3)} for p in parts],
                 sec=round(time.time() - t0, 2))
            if not any(p["cls"] == "upright" for p in parts):
                raise ValueError("SAM 3 found no uprights: nothing for GPT to pick from")

            stage = "gpt"
            send(id=rid, event="gpt_request", prompt=fe.PROMPT.format(bay=req["bay"]), model=req["model"],
                 effort=req["effort"])
            t0 = time.time()
            answer, text, logprobs, request, resp = fe.ask_vlm(annotated, req["bay"], parts, req["model"],
                                                                req["effort"], req["detail"])
            (out / "gpt_request.json").write_text(json.dumps(request, indent=1))
            (out / "gpt_response.json").write_text(json.dumps(resp.model_dump(), indent=1, default=str))
            lp = {k: fe.field_logprob(text, logprobs, k) for k in FIELDS}
            send(id=rid, event="gpt", answer=answer, text=text, sec=round(time.time() - t0, 1),
                 logprob={k: (None if math.isnan(v) else round(v, 4)) for k, v in lp.items()})
        except Exception as e:
            traceback.print_exc()
            send(id=rid, event="error", stage=stage, message=f"{type(e).__name__}: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port_file", required=True, type=Path)
    a = ap.parse_args()
    srv = socket.create_server(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    a.port_file.write_text(str(port))
    print(f"frontend_server: listening on 127.0.0.1:{port}", file=sys.stderr, flush=True)
    conn, _ = srv.accept()
    try:
        serve(conn)
    finally:
        conn.close()
        srv.close()


if __name__ == "__main__":
    main()
