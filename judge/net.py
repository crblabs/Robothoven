"""The two kinds of judge. Both read the rows of passages.features.

Judge: a small transformer that starts from nothing and reads a passage in both directions.
Pretrained: the trained generator, with a new last layer. It already knows a lot about music.
"""
import json
from dataclasses import asdict, dataclass

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from passages import NO_VELOCITY, N_BUCKETS      # first: it makes the folder ../model visible
import model as generator
from tokenizer import COMPOSER0, DUR0, NOTE0, N_VEL, ONSET0, PAD, SEG


@dataclass
class Config:
    outputs: int
    layers: int = 5
    dim: int = 192
    heads: int = 6
    hidden: int = 384
    dropout: float = 0.15


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.heads = c.heads
        self.norm1, self.norm2 = nn.RMSNorm(c.dim), nn.RMSNorm(c.dim)
        self.qkv, self.out = nn.Linear(c.dim, 3 * c.dim, bias=False), nn.Linear(c.dim, c.dim, bias=False)
        self.up, self.down = nn.Linear(c.dim, 2 * c.hidden, bias=False), nn.Linear(c.hidden, c.dim, bias=False)
        self.rope, self.drop = nn.RoPE(c.dim // c.heads), nn.Dropout(c.dropout)

    def __call__(self, x, mask):
        B, T, D = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(B, T, 3, self.heads, -1).transpose(2, 0, 3, 1, 4)
        y = mx.fast.scaled_dot_product_attention(self.rope(q), self.rope(k), v, scale=q.shape[-1] ** -0.5, mask=mask)
        x = x + self.drop(self.out(y.transpose(0, 2, 1, 3).reshape(B, T, D)))
        a, b = mx.split(self.up(self.norm2(x)), 2, axis=-1)
        return x + self.drop(self.down(nn.silu(a) * b))


class Judge(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.tables = [nn.Embedding(n, c.dim) for n in (89, 98, N_BUCKETS + 1, N_BUCKETS + 1, 14)]
        self.blocks = [Block(c) for _ in range(c.layers)]
        self.norm, self.drop = nn.RMSNorm(c.dim), nn.Dropout(c.dropout)
        self.pool, self.head = nn.Linear(c.dim, 1), nn.Linear(2 * c.dim, c.outputs)

    def prepare(self, x):
        return x

    def __call__(self, x):
        real = x[:, :, 0] > 0
        mask = real[:, None, None, :]
        h = sum(table(x[:, :, i]) for i, table in enumerate(self.tables))
        for block in self.blocks:
            h = block(h, mask)
        h = self.norm(h)
        attention = mx.softmax(mx.where(real, self.pool(h)[:, :, 0], -1e9), axis=1)
        weights = real / real.sum(1, keepdims=True)
        pooled = mx.concatenate([(h * w[:, :, None]).sum(1) for w in (attention, weights)], -1)
        return self.head(self.drop(pooled))


class Pretrained(nn.Module):
    """The composer token is always "unknown": the real one would give the answer."""

    def __init__(self, config, outputs, dropout=0.2):
        super().__init__()
        self.body = generator.Model(config)
        self.mix = mx.zeros((config.layers,))             # share of each layer in the result
        self.norm, self.drop = nn.RMSNorm(config.dim), nn.Dropout(dropout)
        self.pool, self.head = nn.Linear(config.dim, 1), nn.Linear(2 * config.dim, outputs)

    def prepare(self, x):
        """Rows of notes -> the tokens of the generator, as in data.encode_notes."""
        rows = []
        for piece in x:
            piece = piece[piece[:, 0] > 0]
            level = np.where(piece[:, 4] == NO_VELOCITY + 1, N_VEL // 2, piece[:, 4] - 1)
            step, part = piece[:, 5], piece[:, 5] // 500
            row = np.full(1 + 3 * len(piece) + part[-1], SEG, np.int32)
            row[0] = COMPOSER0
            at = 1 + 3 * np.arange(len(piece)) + part
            row[at] = NOTE0 + (piece[:, 0] - 1) * N_VEL + level
            row[at + 1], row[at + 2] = ONSET0 + step % 500, DUR0 + piece[:, 6] - 1
            rows.append(row)
        length = -(-max(map(len, rows)) // 128) * 128     # few different sizes
        out = np.full((len(rows), length), PAD, np.int32)
        for i, row in enumerate(rows):
            out[i, :len(row)] = row
        return out

    def __call__(self, x):
        real, h, total = x != PAD, self.body.embed(x), 0
        share = mx.softmax(self.mix)
        for i, block in enumerate(self.body.blocks):
            h, _ = block(h)
            total = total + share[i] * mx.fast.rms_norm(h, None, 1e-5)
        h = self.norm(total)
        attention = mx.softmax(mx.where(real, self.pool(h)[:, :, 0], -1e9), axis=1)
        weights = real / real.sum(1, keepdims=True)
        pooled = mx.concatenate([(h * w[:, :, None]).sum(1) for w in (attention, weights)], -1)
        return self.head(self.drop(pooled))


def from_generator(path, outputs):
    weights, meta = mx.load(str(path), return_metadata=True)
    config = generator.Config(**json.loads(meta["config"]))
    judge = Pretrained(config, outputs)
    judge.body.load_weights(list(weights.items()))
    return judge, config


def save(model, config, path, **meta):
    mx.save_safetensors(str(path), dict(tree_flatten(model.parameters())),
                        {"config": json.dumps(asdict(config)), "kind": json.dumps(type(model).__name__), **{k: json.dumps(v) for k, v in meta.items()}})


def load(path):
    weights, meta = mx.load(str(path), return_metadata=True)
    config = json.loads(meta["config"])
    if json.loads(meta.get("kind", '"Judge"')) == "Pretrained":
        judge = Pretrained(generator.Config(**config), weights["head.weight"].shape[0])
    else:
        judge = Judge(Config(**config))
    judge.load_weights(list(weights.items()))
    judge.eval()
    return judge, {k: json.loads(v) for k, v in meta.items()}


def predict(model, x, temperature=1.0, batch=64):
    """Probabilities, one row per passage."""
    parts = []
    for i in range(0, len(x), batch):
        p = mx.softmax(model(mx.array(model.prepare(x[i:i + batch]))) / temperature, -1)
        mx.eval(p)
        parts.append(np.array(p))
    return np.concatenate(parts)
