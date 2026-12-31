"""Export both style judges for the browser: site/judge.bin (8 bits, one scale per row) and site/judge.json.

  python web/export_judge.py ../judge/out/composer-v2.safetensors ../judge/out/real-v2.safetensors
"""
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

mx.set_default_device(mx.cpu)
here = Path(__file__).parent
blob, judges = bytearray(), {}
for name, file in zip(("composer", "real"), sys.argv[1:]):
    weights, meta = mx.load(file, return_metadata=True)
    tensors = {}
    for key, value in sorted(weights.items()):
        a = np.array(value.astype(mx.float32))
        small = a.ndim == 1 or a.shape[0] == 1 or key.startswith("head")      # these stay exact
        blob += bytes(-len(blob) % 4)
        tensors[key] = {"shape": list(a.shape), "at": len(blob), "bits": 32 if small else 8}
        if small:
            blob += a.astype("<f4").tobytes()
        else:
            scale = np.maximum(np.abs(a).max(1, keepdims=True), 1e-12) / 127
            blob += scale.astype("<f4").tobytes() + np.rint(a / scale).astype(np.int8).tobytes()
    judges[name] = {"version": Path(file).stem, "config": json.loads(meta["config"]), "temperature": json.loads(meta["temperature"]), "tensors": tensors}
(here / "site/judge.bin").write_bytes(blob)
(here / "site/judge.json").write_text(json.dumps(judges))
print(f"{len(blob) / 1e6:.1f} MB")
