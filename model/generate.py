"""Generate short MIDI pieces.

  python generate.py out/7M.safetensors --composer "Beethoven,_Ludwig_van" --n 3
"""
import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

import guard
from model import Config, Model
from tokenizer import BOS, COMPOSER0, DUR0, NOTE0, ONSET0, SEG, VOCAB, decode, write_midi

ids = np.arange(VOCAB)
is_note, is_onset, is_dur = (ids >= NOTE0) & (ids < ONSET0), (ids >= ONSET0) & (ids < DUR0), ids >= DUR0


def sample(logits, allowed, rng, temperature, top_p):
    logits = np.where(allowed, logits / temperature, -np.inf)
    prob = np.exp(logits - logits.max())
    prob /= prob.sum()
    order = np.argsort(-prob)
    keep = order[: np.searchsorted(np.cumsum(prob[order]), top_p) + 1]
    return int(rng.choice(keep, p=prob[keep] / prob[keep].sum()))


def compose(model, composer, seed, seconds=30, temperature=0.95, top_p=0.95, max_tokens=2000):
    """Return the notes of one new piece. Tokens that would break the format are never drawn."""
    rng, tokens = np.random.default_rng(seed), [BOS, composer]
    logits, cache = model(mx.array([tokens]))
    seg, onset, silent = 0, 0, 0
    while len(tokens) < max_tokens:
        last = tokens[-1]
        if NOTE0 <= last < ONSET0:
            allowed = is_onset & (ids >= ONSET0 + onset)       # time never goes back
        elif ONSET0 <= last < DUR0:
            allowed = is_dur
        else:
            allowed = is_note.copy()
            allowed[SEG] = silent < 1                          # at most one empty segment
        x = sample(np.array(logits[0, -1].astype(mx.float32)), allowed, rng, temperature, top_p)
        if x == SEG:
            seg, onset, silent = seg + 1, 0, silent + (last == SEG)
        elif ONSET0 <= x < DUR0:
            onset, silent = x - ONSET0, 0
        tokens.append(x)
        if seg * 5 + onset / 100 >= seconds:
            break
        logits, cache = model(mx.array([[x]]), cache, len(tokens) - 1)
    return [n for n in decode(tokens) if n[0] < seconds]


if __name__ == "__main__":
    guard.start(limit_gb=8, cache_gb=1)
    p = argparse.ArgumentParser()
    p.add_argument("weights")
    p.add_argument("--composer", default="Beethoven,_Ludwig_van")
    p.add_argument("--seconds", type=float, default=30)
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--temperature", type=float, default=0.95)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--out", default="out")
    a = p.parse_args()
    weights, meta = mx.load(a.weights, return_metadata=True)
    model = Model(Config(**json.loads(meta["config"])))
    model.load_weights(list(weights.items()))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for i in range(a.n):
        t0 = time.perf_counter()
        notes = compose(model, json.loads(meta["composers"]).get(a.composer, COMPOSER0), i, a.seconds, a.temperature, a.top_p)
        path = Path(a.out) / f"sample_{i + 1}.mid"
        write_midi(notes, path)
        print(f"{path}: {len(notes)} notes, generated in {time.perf_counter() - t0:.1f} s")
