"""Small causal transformer with swappable parts.

Each part is picked by name in Config. To try a new idea, write a class, add it to the
matching table (NORMS, FFNS, POSITIONS or MIXERS) and select it on the command line:

  python train.py --size 7M --set ffn=gelu position=learned
"""
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn

from tokenizer import VOCAB


@dataclass
class Config:
    layers: int
    dim: int
    heads: int
    hidden: int
    norm: str = "rms"            # rms | layer
    ffn: str = "swiglu"          # swiglu | gelu
    position: str = "rope"       # rope | learned | none
    mixer: str = "attention"     # attention
    qk_norm: bool = True
    max_context: int = 8192      # only used by position=learned


SIZES = {
    "3M": Config(6, 192, 3, 512),
    "7M": Config(8, 256, 4, 704),
    "22M": Config(12, 384, 6, 1024),
    "61M": Config(12, 640, 10, 1728),
}


class SwiGLU(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.up = nn.Linear(c.dim, 2 * c.hidden, bias=False)
        self.down = nn.Linear(c.hidden, c.dim, bias=False)

    def __call__(self, x):
        a, b = mx.split(self.up(x), 2, axis=-1)
        return self.down(nn.silu(a) * b)


class GELU(nn.Module):
    """Classic GPT-2 block, widened to match the parameter count of SwiGLU."""

    def __init__(self, c):
        super().__init__()
        self.up = nn.Linear(c.dim, c.hidden * 3 // 2, bias=False)
        self.down = nn.Linear(c.hidden * 3 // 2, c.dim, bias=False)

    def __call__(self, x):
        return self.down(nn.gelu(self.up(x)))


class Attention(nn.Module):
    """A mixer maps (x, cache) to (y, new cache). The cache is what generation keeps."""

    def __init__(self, c):
        super().__init__()
        self.heads, head_dim = c.heads, c.dim // c.heads
        self.qkv = nn.Linear(c.dim, 3 * c.dim, bias=False)
        self.down = nn.Linear(c.dim, c.dim, bias=False)
        self.q_norm = nn.RMSNorm(head_dim) if c.qk_norm else nn.Identity()
        self.k_norm = nn.RMSNorm(head_dim) if c.qk_norm else nn.Identity()
        self.rope = nn.RoPE(head_dim) if c.position == "rope" else None

    def __call__(self, x, cache=None):
        B, T, D = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.heads, -1).transpose(2, 0, 3, 1, 4)
        q, k, v = self.q_norm(qkv[0]), self.k_norm(qkv[1]), qkv[2]
        if self.rope is not None:
            offset = 0 if cache is None else cache[0].shape[2]
            q, k = self.rope(q, offset=offset), self.rope(k, offset=offset)
        if cache is not None:
            k, v = mx.concatenate([cache[0], k], 2), mx.concatenate([cache[1], v], 2)
        y = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=q.shape[-1] ** -0.5, mask="causal" if T > 1 else None)
        return self.down(y.transpose(0, 2, 1, 3).reshape(B, T, D)), (k, v)


NORMS = {"rms": nn.RMSNorm, "layer": nn.LayerNorm}
FFNS = {"swiglu": SwiGLU, "gelu": GELU}
MIXERS = {"attention": Attention}
POSITIONS = {"rope", "learned", "none"}


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm1, self.norm2 = NORMS[c.norm](c.dim), NORMS[c.norm](c.dim)
        self.mixer, self.ffn = MIXERS[c.mixer](c), FFNS[c.ffn](c)

    def __call__(self, x, cache=None):
        y, cache = self.mixer(self.norm1(x), cache)
        x = x + y
        return x + self.ffn(self.norm2(x)), cache


class Model(nn.Module):
    def __init__(self, c):
        super().__init__()
        assert c.position in POSITIONS, c.position
        self.embed = nn.Embedding(VOCAB, c.dim)
        self.embed.weight = mx.random.normal((VOCAB, c.dim), scale=0.02)
        if c.position == "learned":
            self.pos = nn.Embedding(c.max_context, c.dim)
            self.pos.weight = self.pos.weight * 0.02 * c.dim ** 0.5
        self.blocks = [Block(c) for _ in range(c.layers)]
        self.norm = NORMS[c.norm](c.dim)
        for b in self.blocks:              # residual branches start at zero
            b.mixer.down.weight = mx.zeros_like(b.mixer.down.weight)
            b.ffn.down.weight = mx.zeros_like(b.ffn.down.weight)

    def __call__(self, x, cache=None, offset=0):
        """`offset` is the number of tokens already in the cache."""
        T, x, new = x.shape[1], self.embed(x), []
        if "pos" in self:
            x = x + self.pos(mx.arange(offset, offset + T))
        for i, block in enumerate(self.blocks):
            x, c = block(x, None if cache is None else cache[i])
            new.append(c)
        return self.embed.as_linear(self.norm(x)), new
