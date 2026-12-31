"""python check_model.py : for every variant, cached generation must match the full pass."""
from dataclasses import replace

import mlx.core as mx

from model import FFNS, NORMS, POSITIONS, SIZES, Model
from tokenizer import VOCAB

mx.set_default_device(mx.cpu)              # GPU rounding exceeds the tight limit below

variants = [{}] + [{"ffn": f} for f in FFNS] + [{"norm": n} for n in NORMS] \
    + [{"position": p} for p in sorted(POSITIONS)] + [{"qk_norm": False}]
x = mx.random.randint(0, VOCAB, (1, 40))
for v in variants:
    model = Model(replace(SIZES["3M"], **v))
    for b in model.blocks:                 # undo the zero start, which would hide errors
        b.mixer.down.weight = mx.random.normal(b.mixer.down.weight.shape, scale=0.05)
        b.ffn.down.weight = mx.random.normal(b.ffn.down.weight.shape, scale=0.05)
    full, _ = model(x)
    out, cache = model(x[:, :10])
    for i in range(10, 40):
        step, cache = model(x[:, i:i + 1], cache, i)
        out = mx.concatenate([out, step], 1)
    changed = mx.concatenate([x[:, :30], (x[:, 30:] + 1) % VOCAB], 1)
    causal = mx.abs(model(changed)[0][:, :30] - full[:, :30]).max().item()
    err = mx.abs(full - out).max().item()
    assert err < 1e-3 and causal < 1e-3, (v, err, causal)
    print("ok", v or "default")
