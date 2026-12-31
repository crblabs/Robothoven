"""Score new Beethoven pieces and write the best, the middle and the worst as MIDI files.

  python listen.py out/fakes-new.npz      pieces never used to train the judges
"""
import json
import sys

import numpy as np

import passages as P                      # first: it makes the folder ../model visible
import guard
from score import Scorer
from tokenizer import write_midi

guard.start()
fake = P.Generated(sys.argv[1])
rows = [i for i in fake.rows if fake.label[i] == P.BEETHOVEN]
pieces = []
for i in rows:
    a, b = fake.offsets[i], fake.offsets[i + 1]
    o, d, p, v = (x[a:b] for x in fake.arrays)
    pieces.append([(float(s) / 1000, float(l) / 1000, int(q), int(w)) for s, l, q, w in zip(o, d, p, v) if s < 30000])
result = Scorer().score(pieces)
order = sorted(range(len(pieces)), key=lambda i: -result[i]["score"])
folder = P.HERE / "out" / "listen"
folder.mkdir(parents=True, exist_ok=True)
middle = len(order) // 2
table = []
for name, group in (("best", order[:3]), ("middle", order[middle - 1:middle + 2]), ("worst", order[-3:])):
    for k, i in enumerate(group, 1):
        write_midi(pieces[i], folder / f"{name}_{k}.mid")
        table.append({"file": f"{name}_{k}.mid", "row": int(rows[i]), "notes": len(pieces[i]), **result[i]})
for key in ("style", "real", "score"):
    print(key, np.percentile([r[key] for r in result], [5, 25, 50, 75, 95]).round(3).tolist())
print(json.dumps(table, indent=1, ensure_ascii=False))
(folder / "scores.json").write_text(json.dumps({"pieces": len(pieces), "chosen": table, "all": result}, indent=1, ensure_ascii=False))
