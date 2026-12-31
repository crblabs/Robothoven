"""Generate many pieces at once with a trained generator, for the real-or-generated judge.

  python make_fakes.py ../model/runs/base-7M/step0096189.safetensors --n 2400 --out out/fakes-7M.npz

40% of the pieces are asked in the style of Beethoven. Half of them start like the beginning of a
piece, half like the middle. Pieces never draw a token that breaks the format, as in generate.py.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import passages as P                      # first: it makes the folder ../model visible
import mlx.core as mx
from mlx.utils import tree_map

import guard
from model import Config, Model
from tokenizer import BOS, DUR0, NOTE0, ONSET0, SEG, VOCAB, decode

ids = mx.arange(VOCAB)


class FixedCache:
    """The memory of the attention, with its full size from the start.

    model.py makes it longer at each step. That is fine for one piece. For 32 pieces, it leaves
    hundreds of large buffers of different sizes, and MLX keeps them.
    """

    def __init__(self, model, batch, length):
        self.model, self.at, heads = model, 0, model.blocks[0].mixer.heads
        shape = (batch, heads, length, model.embed.weight.shape[1] // heads)
        self.k = [mx.zeros(shape, mx.bfloat16) for _ in model.blocks]
        self.v = [mx.zeros(shape, mx.bfloat16) for _ in model.blocks]

    def __call__(self, tokens):
        """Same computation as Model, for position=rope."""
        x, (B, T), start, end = self.model.embed(tokens), tokens.shape, self.at, self.at + tokens.shape[1]
        for i, block in enumerate(self.model.blocks):
            m, h = block.mixer, block.norm1(x)
            qkv = m.qkv(h).reshape(B, T, 3, m.heads, -1).transpose(2, 0, 3, 1, 4)
            q, k = m.rope(m.q_norm(qkv[0]), offset=start), m.rope(m.k_norm(qkv[1]), offset=start)
            self.k[i][:, :, start:end] = k
            self.v[i][:, :, start:end] = qkv[2]
            y = mx.fast.scaled_dot_product_attention(q, self.k[i][:, :, :end], self.v[i][:, :, :end],
                                                     scale=q.shape[-1] ** -0.5, mask="causal" if T > 1 else None)
            x = x + m.down(y.transpose(0, 2, 1, 3).reshape(B, T, -1))
            x = x + block.ffn(block.norm2(x))
        self.at = end
        logits = self.model.embed.as_linear(self.model.norm(x[:, -1:]))
        mx.eval(logits, self.k, self.v)
        return logits


def compose_batch(model, composer, bos, temperature, seconds, top_p=0.95):
    """Same rules as generate.compose, for a batch. All pieces of a batch share `bos`."""
    B = len(composer)
    prompt = np.stack([np.full(B, BOS), composer], 1) if bos else composer[:, None]
    tokens, seg, onset, silent = [prompt], np.zeros(B, int), np.zeros(B, int), np.zeros(B, int)
    last, done = prompt[:, -1], np.zeros(B, bool)
    limit = int(seconds * 60)                             # 20 notes per second at most
    run = FixedCache(model, B, limit + 2)
    logits = run(mx.array(prompt))
    temp = mx.array(temperature[:, None], mx.float32)
    for _ in range(limit):
        after_note, after_onset = (last >= NOTE0) & (last < ONSET0), (last >= ONSET0) & (last < DUR0)
        free = ~after_note & ~after_onset
        col = lambda v: mx.array(v)[:, None]
        allowed = ((col(after_note) & (ids >= col(ONSET0 + onset)) & (ids < DUR0))
                   | (col(after_onset) & (ids >= DUR0))
                   | (col(free) & (((ids >= NOTE0) & (ids < ONSET0)) | (col(silent < 1) & (ids == SEG)))))
        z = mx.where(allowed, logits[:, -1].astype(mx.float32) / temp, -mx.inf)
        order = mx.argsort(-z, axis=-1)
        prob = mx.softmax(mx.take_along_axis(z, order, -1), -1)
        before = mx.cumsum(prob, -1) - prob
        choice = mx.random.categorical(mx.where(before < top_p, mx.log(prob), -mx.inf))
        x = mx.take_along_axis(order, choice[:, None], -1)
        logits = run(x)
        new = np.array(x)[:, 0]
        tokens.append(new[:, None])
        is_seg, is_onset = new == SEG, (new >= ONSET0) & (new < DUR0)
        silent = np.where(is_seg, silent + (last == SEG), np.where(is_onset, 0, silent))
        seg += is_seg
        onset = np.where(is_seg, 0, np.where(is_onset, new - ONSET0, onset))
        last = new
        done |= seg * 5 + onset / 100 >= seconds
        if done.all():
            break
    return [[n for n in decode(row[2 if bos else 1:]) if n[0] < seconds] for row in np.concatenate(tokens, 1)]


def load_generator(path):
    weights, meta = mx.load(str(path), return_metadata=True)
    model = Model(Config(**json.loads(meta["config"])))
    model.load_weights(list(weights.items()))
    model.update(tree_map(lambda w: w.astype(mx.bfloat16), model.parameters()))
    return model, json.loads(meta["composers"])


def save_pieces(path, pieces, **columns):
    lengths = [len(n) for n in pieces]
    flat = np.array([n for piece in pieces for n in piece], dtype=np.float64).reshape(-1, 4)
    np.savez(path, onset=np.rint(flat[:, 0] * 1000), duration=np.rint(flat[:, 1] * 1000), pitch=flat[:, 2],
             velocity=flat[:, 3], offsets=np.cumsum([0] + lengths), **columns)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights", nargs="+")
    p.add_argument("--n", type=int, default=2400)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--seconds", type=float, default=45)
    p.add_argument("--temperatures", type=float, nargs="+", default=[0.85, 0.95, 1.05, 1.15])
    p.add_argument("--beethoven-only", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    guard.start()
    rng = np.random.default_rng(a.seed)
    mx.random.seed(a.seed)
    generators = [load_generator(w) for w in a.weights]
    pieces, labels, boses, temps, t0 = [], [], [], [], time.time()
    batch = 0
    while len(pieces) < a.n:
        model, composers = generators[batch % len(generators)]
        bos = (batch // len(generators)) % 2 == 0
        batch += 1
        label = np.where(rng.random(a.batch) < 0.4, P.BEETHOVEN, rng.integers(len(P.NAMED), size=a.batch))
        if a.beethoven_only:
            label[:] = P.BEETHOVEN
        temperature = rng.choice(a.temperatures, a.batch)
        pieces += compose_batch(model, np.array([composers[P.NAMED[c]] for c in label]), bos, temperature, a.seconds)
        labels += label.tolist()
        boses += [bos] * a.batch
        temps += temperature.tolist()
        order = rng.permutation(len(pieces))               # so that every fold holds every kind
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        save_pieces(a.out, [pieces[i] for i in order], label=np.array(labels)[order], bos=np.array(boses)[order],
                    temperature=np.array(temps)[order])
        print(f"{len(pieces)} pieces, {(time.time() - t0) / len(pieces):.2f} s each, "
              f"{np.mean([len(x) for x in pieces[-a.batch:]]):.0f} notes, {guard.report()}", flush=True)
