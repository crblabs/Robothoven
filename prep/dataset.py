"""Random windows of N notes from the note store, with optional changes of key, tempo and loudness.

    data = NoteWindows("train", n_notes=512, transpose=5, tempo=0.1, velocity=10)
    for batch in data.batches(16, epoch=0):
        batch["pitch"]      # shape (16, 512)
        batch["onset"]      # ms, the first note of each window is at 0
        batch["composer"]   # shape (16,): see composers.csv

Fine-tuning on Beethoven: NoteWindows("train", 512, rows=np.load(OUT / "train.beethoven.npy")).
"""

import numpy as np

from config import FIELDS, OUT, PITCH_MAX, PITCH_MIN


class NoteWindows:
    def __init__(
        self,
        split,
        n_notes=512,
        rows=None,  # use these performances only, for example train.beethoven.npy
        per_movement=10,  # performances of one movement in one epoch (None: all)
        transpose=0,  # up to this many semitones up or down
        tempo=0.0,  # 0.1: from 10% slower to 10% faster
        velocity=0,  # up to this much louder or softer
        seed=0,
        root=OUT,
    ):
        def load(name):
            return np.load(root / f"{split}.{name}.npy", mmap_mode="r")

        self.notes = {k: load(k) for k in FIELDS}
        self.offsets = np.array(load("offsets"))
        self.movement = np.array(load("movement"))
        self.composer = np.array(load("composer"))
        rows = np.arange(len(self.movement)) if rows is None else np.asarray(rows)
        self.rows = rows[np.diff(self.offsets)[rows] >= n_notes]  # shorter performances are skipped
        self.n_notes, self.per_movement, self.seed = n_notes, per_movement, seed
        self.transpose, self.tempo, self.velocity = transpose, tempo, velocity

    def epoch_windows(self, epoch):
        """(row, first note) pairs in random order. Long performances give more windows."""
        rng = np.random.default_rng([self.seed, epoch])
        rows = rng.permutation(self.rows)
        if self.per_movement:
            order = np.argsort(self.movement[rows], kind="stable")
            m = self.movement[rows][order]
            first = np.flatnonzero(np.append(True, m[1:] != m[:-1]))
            rank = np.arange(len(m)) - np.repeat(first, np.diff(np.append(first, len(m))))
            rows = rows[order[rank < self.per_movement]]
        length = np.diff(self.offsets)[rows]
        rows, length = (np.repeat(x, length // self.n_notes) for x in (rows, length))
        start = rng.integers(0, length - self.n_notes + 1)
        return rng.permutation(np.stack([rows, start], axis=1))

    def window(self, row, start, rng=None):
        """One window as int32 arrays. With rng, apply the random changes."""
        a = self.offsets[row] + start
        w = {k: self.notes[k][a : a + self.n_notes].astype(np.int32) for k in FIELDS}
        w["onset"] -= w["onset"][0]
        if rng is None:
            return w
        if self.transpose:
            low = max(-self.transpose, PITCH_MIN - w["pitch"].min())
            high = min(self.transpose, PITCH_MAX - w["pitch"].max())
            w["pitch"] += int(rng.integers(low, high + 1))
        if self.tempo:
            speed = rng.uniform(1 - self.tempo, 1 + self.tempo)
            for k in ("onset", "duration"):
                w[k] = np.rint(w[k] / speed).astype(np.int32)
            w["duration"] = np.maximum(w["duration"], 1)
        if self.velocity:
            shift = int(rng.integers(-self.velocity, self.velocity + 1))
            w["velocity"] = np.clip(w["velocity"] + shift, 1, 127)
        return w

    def batches(self, size, epoch=0):
        rng = np.random.default_rng([self.seed, epoch, 1])
        windows = self.epoch_windows(epoch)
        for i in range(0, len(windows) - size + 1, size):
            part = windows[i : i + size]
            items = [self.window(r, s, rng) for r, s in part]
            batch = {k: np.stack([w[k] for w in items]) for k in FIELDS}
            batch["composer"] = self.composer[part[:, 0]]
            yield batch


if __name__ == "__main__":
    import time

    import guard

    guard.start(limit_gb=4)
    data = NoteWindows("train", 512, transpose=5, tempo=0.1, velocity=10)
    print(f"{len(data.rows):,} performances, {len(data.epoch_windows(0)):,} windows in one epoch")
    start = time.time()
    for n, batch in enumerate(data.batches(16)):  # noqa: B007
        if n == 499:
            break
    print({k: (v.shape, str(v.dtype)) for k, v in batch.items()})
    print(f"{500 * 16 / (time.time() - start):,.0f} windows per second")
