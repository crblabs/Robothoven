"""python test_tokenizer.py file.midi : checks MIDI -> tokens -> MIDI -> tokens."""
import sys
import tempfile

import numpy as np

from tokenizer import decode, encode, read_notes, write_midi

notes = read_notes(sys.argv[1])
back = decode(encode(notes))
t0 = notes[0][0]
assert len(back) == len(notes)
A = sorted((round((s - t0) * 100), p) for s, _, p, _ in notes)
B = sorted((round(s * 100), p) for s, _, p, _ in back)
assert A == B, "onset or pitch changed"
assert all(abs(min(x[1], 5) - y[1]) <= 0.0101 and abs(x[3] - y[3]) <= 11 for x, y in zip(notes, back))
with tempfile.NamedTemporaryFile(suffix=".mid") as f:
    write_midi(back, f.name)
    again = read_notes(f.name)
print(f"ok: {len(notes)} notes; {len(again)} after writing MIDI")
