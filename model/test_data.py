"""python test_data.py ../data/prepared : checks tokens, augmentation limits and the cap."""
import sys

import numpy as np

from data import Notes, composer_tokens, encode_notes
from tokenizer import EOS, NOTE0, ONSET0, VOCAB, decode, encode

folder = sys.argv[1]
composers = composer_tokens(folder)
store = Notes(folder, "train", composers)
for i in np.linspace(0, len(store.offsets) - 2, 20).astype(int):
    o, d, p, v = (np.array(x[store.offsets[i]:store.offsets[i + 1]]) for x in store.arrays)
    slow = decode(encode([(a / 1000, b / 1000, int(c), int(e)) for a, b, c, e in zip(o, d, p, v)]))
    fast = decode(encode_notes(o.astype(float), d.astype(float), p, v.astype(int)))
    assert len(slow) == len(fast) == len(o), i
    # Exact halves may round to neighbouring 10 ms steps.
    assert np.abs(np.array(slow) - np.array(fast)).max() < 0.0101, i
x = store.batch(0, 64, 2049, augment=True)
assert x.shape == (64, 2049) and x.min() >= 0 and x.max() < VOCAB
assert (x == store.batch(0, 64, 2049, augment=True)).all() and (x != store.batch(1, 64, 2049, augment=True)).any()
for row in x:
    for piece in np.split(row, np.flatnonzero(row == EOS) + 1):
        starts = [n[0] for n in decode(piece)]
        assert starts == sorted(starts), "time goes back"
notes = ((x >= NOTE0) & (x < ONSET0)).sum()
print(f"ok: {len(store.offsets) - 1:,} performances, {store.notes_per_epoch / 1e6:.1f}M notes per epoch, "
      f"{x.size / notes:.2f} tokens per note, {(x == 1).mean() * 2049:.2f} piece starts per window")
print("most recorded:", list(composers)[:5])
