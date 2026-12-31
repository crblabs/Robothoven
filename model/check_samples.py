"""Compare generated pieces with real Beethoven passages from the validation split.

  python check_samples.py runs/base-7M/step0096189.safetensors

Results go to out/check_samples.json. The 3 pieces closest to the real medians go to out/matin/.
These numbers find broken pieces. They do not measure beauty.
"""
import argparse
import csv
import json
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import mlx.core as mx
import numpy as np

import guard
from data import encode_notes
from generate import compose
from model import Config, Model
from tokenizer import BOS, COMPOSER0, decode, write_midi

BEETHOVEN, SECONDS = "Beethoven,_Ludwig_van", 30
TEMPERATURES, SEEDS, N_REAL, PER_MOVEMENT = (0.85, 0.95, 1.05), range(20), 60, 10
HERE = Path(__file__).parent
DATA = HERE.parent / "data" / "prepared"


def measure(notes):
    pitches, velocity = [n[2] for n in notes], [n[3] for n in notes]
    seen, repeated = set(), 0
    grams = [tuple(pitches[i:i + 8]) for i in range(len(pitches) - 7)]
    for gram in grams:
        repeated += gram in seen
        seen.add(gram)
    return {"notes": len(notes), "last_note_s": notes[-1][0] if notes else 0,
            "velocity_mean": float(np.mean(velocity)) if notes else 0,
            "velocity_std": float(np.std(velocity)) if notes else 0,
            "distinct_pitches": len(set(pitches)), "repetition": repeated / max(1, len(grams))}


def real_passages():
    """One passage per performance, random start, rounded by the tokens like the generated pieces."""
    rng = np.random.default_rng(0)
    load = lambda name: np.load(DATA / f"val.{name}.npy", mmap_mode="r")
    arrays, offsets = [load(n) for n in ("onset", "duration", "pitch", "velocity")], load("offsets")
    with open(DATA / "val.csv", encoding="utf-8", newline="") as f:
        rows = [(i, r) for i, r in enumerate(csv.DictReader(f)) if r["composer"] == BEETHOVEN]
    used, found = {}, []
    for k in rng.permutation(len(rows)):
        i, row = rows[k]
        onset, duration, pitch, velocity = (np.array(x[offsets[i]:offsets[i + 1]]) for x in arrays)
        starts = np.flatnonzero(onset <= onset[-1] - SECONDS * 1000)      # 30 s must remain
        movement = row["movement_id"]
        if len(starts) == 0 or used.get(movement, 0) >= PER_MOVEMENT:
            continue
        a = int(rng.choice(starts))
        b = int(np.searchsorted(onset, onset[a] + SECONDS * 1000))
        tokens = encode_notes(onset[a:b].astype(float), duration[a:b].astype(float), pitch[a:b], velocity[a:b])
        found.append({"id": row["id"], "movement": movement, **measure(decode([BOS, COMPOSER0, *tokens]))})
        used[movement] = used.get(movement, 0) + 1
        if len(found) == N_REAL:
            break
    return found


def generate_group(job):
    file, temperature = job
    weights, meta = mx.load(file, return_metadata=True)
    model = Model(Config(**json.loads(meta["config"])))
    model.load_weights(list(weights.items()))
    composer = json.loads(meta["composers"])[BEETHOVEN]
    return [(temperature, seed, compose(model, composer, seed, SECONDS, temperature)) for seed in SEEDS]


def summary(group):
    return {k: dict(zip(("p10", "median", "p90"), np.percentile([g[k] for g in group], [10, 50, 90]).round(3).tolist()))
            for k in ("notes", "last_note_s", "velocity_mean", "velocity_std", "distinct_pitches", "repetition")}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights")
    file = p.parse_args().weights
    limit_memory = partial(guard.start, limit_gb=8, cache_gb=1)         # each worker has its own limit
    limit_memory()
    real = real_passages()
    reference = summary(real)
    limit = float(np.percentile([r["repetition"] for r in real], 90))
    with get_context("spawn").Pool(len(TEMPERATURES), initializer=limit_memory) as pool:
        made = [piece for group in pool.map(generate_group, [(file, t) for t in TEMPERATURES]) for piece in group]
    pieces = []
    for temperature, seed, notes in made:
        m = measure(notes)
        # Distance: mean gap to the real medians, in units of the real 10 to 90 percent range.
        gaps = [abs(m[k] - s["median"]) / max(s["p90"] - s["p10"], 1e-6) for k, s in reference.items()]
        pieces.append({"temperature": temperature, "seed": seed, **m, "distance": float(np.mean(gaps))})
    groups = {"real": real, **{str(t): [x for x in pieces if x["temperature"] == t] for t in TEMPERATURES}}
    report = {name: {"pieces": len(g), **summary(g), "too_repetitive": sum(x["repetition"] > limit for x in g),
                     "under_60_notes": sum(x["notes"] < 60 for x in g)} for name, g in groups.items()}
    best = sorted(pieces, key=lambda x: x["distance"])[:3]
    folder = HERE / "out" / "matin"
    folder.mkdir(parents=True, exist_ok=True)
    for x in best:
        notes = next(n for t, s, n in made if (t, s) == (x["temperature"], x["seed"]))
        write_midi(notes, folder / f"beethoven_t{x['temperature']}_seed{x['seed']}.mid")
    result = {"checkpoint": file, "repetition_limit": limit, "summary": report, "best": best,
              "real": real, "generated": pieces}
    (HERE / "out" / "check_samples.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
    for name, r in report.items():
        print(name, json.dumps(r))
    print("best", json.dumps(best, indent=1))
