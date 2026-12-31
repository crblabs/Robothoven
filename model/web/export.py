"""Export a checkpoint for the browser: site/model.bin (float16), site/model.json, and reference.json for test.mjs.

  python web/export.py runs/base-7M/step0096189.safetensors
"""
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from model import Config, Model

mx.set_default_device(mx.cpu)
here = Path(__file__).parent
weights, meta = mx.load(sys.argv[1], return_metadata=True)
config, composers = json.loads(meta["config"]), json.loads(meta["composers"])
half = {k: np.array(v.astype(mx.float32)).astype("<f2") for k, v in sorted(weights.items())}
tensors, offset = {}, 0
for name, a in half.items():
    tensors[name] = {"shape": list(a.shape), "offset": offset}
    offset += a.size
(here / "site/model.bin").write_bytes(b"".join(a.tobytes() for a in half.values()))
(here / "site/model.json").write_text(json.dumps({"checkpoint": f"{Path(sys.argv[1]).parent.name}/{Path(sys.argv[1]).stem}",
                                                  "config": config, "composers": composers, "tensors": tensors}))
model = Model(Config(**config))
model.load_weights([(k, mx.array(a.astype("f4"))) for k, a in half.items()])
rng = np.random.default_rng(0)             # 100 plausible notes: long enough to exercise the cache
tokens = [1, composers.get("Beethoven,_Ludwig_van", 4)]
for i in range(100):
    tokens += [64 + int(rng.integers(1056)), 1120 + i * 4, 1620 + int(rng.integers(300))]
logits = np.array(model(mx.array([tokens]))[0][0].astype(mx.float32))
(here / "reference.json").write_text(json.dumps({"tokens": tokens, "logits": np.round(logits[::25], 4).tolist()}))
print(f"{offset * 2 / 1e6:.1f} MB")
