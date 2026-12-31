"""Turn the note store (data/prepared) into training windows of tokens, on the fly.

A window is [BOS if the piece starts here] composer note note ... and, when a piece ends
early, EOS and the start of another piece. A movement with many recordings counts as
`cap` recordings at most, so famous pieces do not dominate.
"""
import csv
from pathlib import Path

import numpy as np

from tokenizer import (BOS, COMPOSER0, DUR0, EOS, N_COMPOSERS, N_VEL, NOTE0, ONSET0, SEG, VEL_STEP)


def encode_notes(onset, duration, pitch, velocity):
    """Times in ms, sorted by onset. Same tokens as tokenizer.encode, without BOS, composer, EOS."""
    step = np.rint((onset - onset[0]) / 10).astype(np.int64)
    seg = step // 500
    out = np.empty(3 * len(step) + seg[-1], np.int32)
    out.fill(SEG)
    at = 3 * np.arange(len(step)) + seg            # each new segment shifts the notes by one SEG
    out[at] = NOTE0 + (pitch.astype(np.int64) - 21) * N_VEL + np.minimum(velocity // VEL_STEP, N_VEL - 1)
    out[at + 1] = ONSET0 + step % 500
    out[at + 2] = DUR0 + np.clip(np.rint(duration / 10), 1, 500).astype(np.int64) - 1
    return out


def composer_tokens(folder):
    """Give a token to the most recorded composers of the train split; the others share COMPOSER0."""
    with open(Path(folder) / "composers.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))[1:]
    names = {int(r[0]): r[1] for r in rows}
    ids, counts = np.unique(np.load(Path(folder) / "train.composer.npy"), return_counts=True)
    top = ids[np.argsort(-counts, kind="stable")][:N_COMPOSERS - 1]
    return {names[int(c)]: (int(c), COMPOSER0 + 1 + i) for i, c in enumerate(top)}


class Notes:
    def __init__(self, folder, split, composers, cap=10, only=None):
        load = lambda name: np.load(Path(folder) / f"{split}.{name}.npy", mmap_mode="r")
        self.arrays = [load(n) for n in ("onset", "duration", "pitch", "velocity")]
        self.offsets, movement, composer = np.array(load("offsets")), np.array(load("movement")), np.array(load("composer"))
        self.token = np.full(max(composer.max(), max(c for c, _ in composers.values())) + 1, COMPOSER0)
        for c, token in composers.values():
            self.token[c] = token
        self.composer = composer
        length = np.diff(self.offsets)
        _, index, count = np.unique(movement, return_inverse=True, return_counts=True)
        weight = length * np.minimum(1, cap / count[index])
        if only is not None:
            weight = weight * (composer == composers[only][0])
        self.notes_per_epoch = weight.sum()
        self.cumulative = np.cumsum(weight / weight.sum())

    def window(self, rng, size, augment):
        parts, total = [], 0
        while total < size:
            i = min(int(np.searchsorted(self.cumulative, rng.random(), side="right")), len(self.offsets) - 2)
            a, b = int(self.offsets[i]), int(self.offsets[i + 1])
            # The first piece starts anywhere; starting early gives beginnings their fair share.
            first = 0 if parts else max(0, int(rng.integers(-size // 6, b - a)))
            onset, duration, pitch, velocity = (
                np.array(x[a + first:min(b, a + first + size // 3 + 1)]) for x in self.arrays)
            onset, duration, velocity = onset.astype(np.float64), duration.astype(np.float64), velocity.astype(np.int64)
            if augment:
                low, high = max(-5, 21 - int(pitch.min())), min(5, 108 - int(pitch.max()))
                pitch = pitch.astype(np.int64) + rng.integers(low, high + 1)
                stretch = rng.uniform(0.8, 1.2)
                onset, duration = onset * stretch, duration * stretch
                velocity = np.clip(velocity + rng.integers(-10, 11), 1, 127)
            head = [BOS, self.token[self.composer[i]]] if first == 0 else [self.token[self.composer[i]]]
            part = np.concatenate([head, encode_notes(onset, duration, pitch, velocity), [EOS]])
            parts.append(part)
            total += len(part)
        return np.concatenate(parts)[:size]

    def batch(self, seed, n, size, augment=False):
        """The same seed always gives the same batch, so a resumed run sees new data."""
        rng = np.random.default_rng(seed)
        return np.stack([self.window(rng, size, augment) for _ in range(n)]).astype(np.int32)
