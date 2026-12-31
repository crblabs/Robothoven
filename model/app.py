"""Small local page to try the model: python app.py, then open http://127.0.0.1:8000

It loads the newest checkpoint of runs/, so it also works while a run is still training.
Every piece is saved as MIDI in pieces/.
"""
import argparse
import json
import re
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import mlx.core as mx

import guard
from generate import compose
from model import Config, Model
from tokenizer import write_midi

HERE = Path(__file__).parent
PIECES, SAMPLES = HERE / "pieces", HERE / "piano"
loaded = {}                                    # the model kept in memory: {"file", "model", "composers"}


def checkpoints():
    """Newest first. Runs named test-* are ignored unless nothing else exists."""
    files = sorted((HERE / "runs").glob("*/step*.safetensors"), key=lambda f: f.stat().st_mtime, reverse=True)
    return [f for f in files if not f.parent.name.startswith("test-")] or files


def load(file):
    stamp = file.stat().st_mtime
    if loaded.get("file") != (file, stamp):
        weights, meta = mx.load(str(file), return_metadata=True)
        model = Model(Config(**json.loads(meta["config"])))
        model.load_weights(list(weights.items()))
        mx.eval(model.parameters())
        loaded.update(file=(file, stamp), model=model, composers=json.loads(meta["composers"]))
    return loaded


def load_newest():
    """The newest file may still be half written: fall back on the previous one."""
    error = None
    for file in checkpoints()[:3]:
        try:
            return file, load(file)
        except Exception as e:
            error = e
    raise RuntimeError(f"no usable checkpoint yet ({error})" if error else "no checkpoint yet")


def name(file):
    return f"{file.parent.name}/{file.name}"


class Handler(BaseHTTPRequestHandler):
    def send(self, body, kind="application/json", status=200, extra=()):
        body = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        for key, value in [("Content-Type", kind), ("Content-Length", str(len(body))), *extra]:
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path == "/":
                self.send((HERE / "app.html").read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/info":
                file, state = load_newest()
                self.send({"checkpoints": [name(f) for f in checkpoints()], "newest": name(file),
                           "composers": list(state["composers"])})
            elif url.path == "/api/generate":
                known = {name(f): f for f in checkpoints()}
                file = known.get(q.get("checkpoint"))
                state = load(file) if file else None
                if state is None:
                    file, state = load_newest()
                seed, temperature = int(q.get("seed", 0)), min(max(float(q.get("temperature", 0.95)), 0.5), 1.5)
                t0 = time.perf_counter()
                notes = compose(state["model"], state["composers"].get(q.get("composer"), 4), seed, 30, temperature)
                PIECES.mkdir(exist_ok=True)
                midi = f"{file.parent.name}_{file.stem}_{re.sub('[^A-Za-z]+', '-', q.get('composer', ''))}_{temperature:g}_{seed}.mid"
                write_midi(notes, PIECES / midi)
                self.send({"notes": notes, "midi": midi, "checkpoint": name(file), "seed": seed,
                           "seconds": round(time.perf_counter() - t0, 1)})
            elif url.path.startswith(("/piano/", "/pieces/")):
                folder, kind = (SAMPLES, "audio/mpeg") if url.path.startswith("/piano/") else (PIECES, "audio/midi")
                file = folder / Path(unquote(url.path)).name      # .name: nothing outside the folder
                extra = [("Cache-Control", "max-age=86400")] if folder == SAMPLES else [("Content-Disposition", "attachment")]
                self.send(file.read_bytes(), kind, extra=extra)
            else:
                self.send({"error": "not found"}, status=404)
        except FileNotFoundError:
            self.send({"error": "not found"}, status=404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            self.send({"error": str(e)}, status=500)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    guard.start(limit_gb=8, cache_gb=1)
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8000)
    port = p.parse_args().port
    print(f"http://127.0.0.1:{port}", flush=True)
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()
