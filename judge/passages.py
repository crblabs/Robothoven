"""Passages of 10 to 30 seconds, from real recordings and from generated pieces.

Every passage gets the resolution of the generator (10 ms, 12 loudness levels, 5 s at most per
note). Without this, a judge would detect the file format and not the music.
"""
import csv
import sys
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "prepared"
sys.path.append(str(HERE.parent / "model"))

NAMED = ["Bach,_Johann_Sebastian", "Beethoven,_Ludwig_van", "Brahms,_Johannes", "Chopin,_Frédéric",
         "Debussy,_Claude", "Fauré,_Gabriel", "Haydn,_Joseph", "Joplin,_Scott", "Liszt,_Franz",
         "Mendelssohn,_Felix", "Mozart,_Wolfgang_Amadeus", "Prokofiev,_Sergey", "Rachmaninoff,_Sergei",
         "Satie,_Erik", "Scarlatti,_Domenico", "Schubert,_Franz", "Schumann,_Robert",
         "Scriabin,_Aleksandr", "Tchaikovsky,_Pyotr_Ilyich"]
CLASSES = NAMED + ["other"]
BEETHOVEN = NAMED.index("Beethoven,_Ludwig_van")
MAX_NOTES = 384
FEATURES = 7                              # pitch, interval, gap, duration, loudness, exact start, exact duration
NO_VELOCITY = 12
DEV_SHARE = 0.12                          # share of the train works kept to choose the best step

# About 6 buckets per octave of time. Gaps up to 20 ms count as "together": they depend on
# the transcription more than on the music.
EDGES = np.unique(np.round(3 * 2 ** (np.arange(44) / 6)).astype(int))
N_BUCKETS = len(EDGES) + 1


def quantize(onset, duration, velocity):
    """ms -> 10 ms steps and loudness levels, exactly like tokenizer.py."""
    return (np.rint((onset - onset[0]) / 10).astype(np.int64),
            np.clip(np.rint(duration / 10), 1, 500).astype(np.int64),
            np.minimum(velocity // 11, 11).astype(np.int64))


def features(step, dur, pitch, level):
    """One row of integers per note. Pitch 0 is padding, so the first 5 values are shifted by 1."""
    order = np.lexsort((pitch, step))
    step, dur, pitch, level = (x[order][:MAX_NOTES] for x in (step, dur, pitch.astype(np.int64), level))
    out = np.zeros((MAX_NOTES, FEATURES), np.int32)
    n = len(step)
    out[:n, 0] = pitch - 21 + 1
    out[:n, 1] = np.clip(np.diff(pitch, prepend=pitch[0]), -48, 48) + 48 + 1
    out[:n, 2] = np.searchsorted(EDGES, np.diff(step, prepend=0), side="right") + 1
    out[:n, 3] = np.searchsorted(EDGES, dur, side="right") + 1
    out[:n, 4] = level + 1
    out[:n, 5], out[:n, 6] = step - step[0], dur
    return out


def dev_works(works):
    """Stable choice of whole works for development: the same share for every composer."""
    by_composer = {}
    for composer, work in set(works):
        by_composer.setdefault(composer if composer in NAMED else "other", []).append((composer, work))
    chosen = set()
    for group in by_composer.values():
        group.sort(key=lambda w: zlib.crc32("/".join(w).encode()))
        chosen.update(group[:max(1, round(DEV_SHARE * len(group)))])
    return chosen


class Real:
    """Real recordings. part: fit or dev (both from the train split), or test."""

    def __init__(self, part, folder=DATA):
        split = "test" if part == "test" else "train"
        load = lambda n: np.load(Path(folder) / f"{split}.{n}.npy", mmap_mode="r")
        self.arrays = [load(n) for n in ("onset", "duration", "pitch", "velocity")]
        self.offsets = np.array(load("offsets"))
        with open(Path(folder) / f"{split}.csv", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        index = {n: i for i, n in enumerate(CLASSES)}
        self.label = np.array([index.get(r["composer"], len(NAMED)) for r in rows])
        self.aria = np.array([r["source"].endswith("Aria-MIDI") for r in rows])
        works = [(r["composer"], r["composition"]) for r in rows]
        numbers = {w: i for i, w in enumerate(dict.fromkeys(works))}
        self.work = np.array([numbers[w] for w in works])
        self.work_names = [" / ".join(w) for w in numbers]
        self.movement = np.array([int(r["movement_id"]) for r in rows])
        seconds = np.array([float(r["seconds"]) for r in rows])
        keep = seconds > 12
        if part != "test":
            held = dev_works(works)
            keep &= np.array([(w in held) == (part == "dev") for w in works])
        self.rows = np.flatnonzero(keep)
        # tree[class][movement][source] -> rows
        self.tree = [{} for _ in CLASSES]
        for i in self.rows:
            self.tree[self.label[i]].setdefault(self.movement[i], {}).setdefault(bool(self.aria[i]), []).append(i)
        self.tree = [[[np.array(s) for s in m.values()] for m in t.values()] for t in self.tree]
        # Same mix of recordings as the generator saw: long pieces weigh more, 10 recordings at most.
        _, inverse, count = np.unique(self.movement[self.rows], return_inverse=True, return_counts=True)
        weight = np.diff(self.offsets)[self.rows] * np.minimum(1, 10 / count[inverse])
        self.natural = []
        for c in range(len(CLASSES)):
            at = np.flatnonzero(self.label[self.rows] == c)
            self.natural.append((self.rows[at], np.cumsum(weight[at]) / max(weight[at].sum(), 1e-9)))

    def pick(self, rng, label):
        """Each movement has the same chance, and each source too when it has several."""
        movements = self.tree[label]
        sources = movements[rng.integers(len(movements))]
        return int(rng.choice(sources[rng.integers(len(sources))]))

    def pick_natural(self, rng, label):
        rows, cumulative = self.natural[label]
        return int(rows[min(np.searchsorted(cumulative, rng.random(), side="right"), len(rows) - 1)])

    def cut(self, rng, i, seconds, from_start=None):
        """A passage of row i in ms. from_start: number of seconds after the start of the piece."""
        a, b = int(self.offsets[i]), int(self.offsets[i + 1])
        onset = self.arrays[0]
        last = int(onset[b - 1])
        t = rng.uniform(0, max(last - seconds * 1000, 1)) if from_start is None \
            else min(from_start * 1000, max(last - seconds * 1000, 0))
        window = onset[a:b]
        s = a + int(np.searchsorted(window, t))
        e = a + int(np.searchsorted(window, float(onset[s]) + seconds * 1000))
        e = min(e, s + MAX_NOTES + 16)
        return tuple(np.array(x[s:e]).astype(np.float64) for x in self.arrays)


class Generated:
    """Pieces written by make_fakes.py. part: fit, dev or test, by seed."""

    def __init__(self, file, part=None):
        z = np.load(file, allow_pickle=False)
        self.arrays = [z[n] for n in ("onset", "duration", "pitch", "velocity")]
        self.offsets, self.label, self.from_bos = z["offsets"], z["label"], z["bos"]
        self.temperature = z["temperature"]
        long_enough = np.diff(self.offsets) >= 40
        fold = np.arange(len(self.label)) % 20
        chosen = {None: fold >= 0, "fit": fold < 16, "dev": (fold == 16) | (fold == 17), "test": fold > 17}[part]
        self.rows = np.flatnonzero(long_enough & chosen)

    def cut(self, rng, i, seconds, from_start=None):
        return Real.cut(self, rng, i, seconds, from_start)


def change(rng, passage, transpose, stretch, loudness):
    """Random key, tempo and loudness."""
    onset, duration, pitch, velocity = passage
    low, high = max(-transpose, 21 - int(pitch.min())), min(transpose, 108 - int(pitch.max()))
    factor = rng.uniform(1 - stretch, 1 + stretch)
    return (onset * factor, duration * factor, pitch + rng.integers(low, high + 1),
            np.clip(velocity + rng.integers(-loudness, loudness + 1), 1, 127))


def corrupt(rng, passage, kind, other=None):
    """Real notes with the music broken on purpose. Each kind keeps most simple statistics."""
    onset, duration, pitch, velocity = (np.array(x) for x in passage)
    onset = onset - onset[0]
    if kind == "blocks":                                  # blocks of 1 s in random order
        block = (onset // 1000).astype(int)
        order = rng.permutation(block.max() + 1)
        onset = onset - block * 1000 + order[block] * 1000
    elif kind == "wrong":                                 # 12% of the notes move by 1 or 2 semitones
        hit = rng.random(len(pitch)) < 0.12
        pitch = np.clip(pitch + hit * rng.choice([-2, -1, 1, 2], len(pitch)), 21, 108)
    elif kind == "hands":                                 # left hand of one piece, right hand of another
        o2, d2, p2, v2 = other
        o2 = o2 - o2[0]
        low, high = pitch < 60, p2 >= 60
        onset, duration, pitch, velocity = (np.concatenate(z) for z in (
            (onset[low], o2[high]), (duration[low], d2[high]), (pitch[low], p2[high]), (velocity[low], v2[high])))
    elif kind == "pitches":                               # same rhythm, same pitches, random order
        pitch = rng.permutation(pitch)
    order = np.lexsort((pitch, onset))
    return onset[order], duration[order], pitch[order], velocity[order]


def to_features(passage):
    onset, duration, pitch, velocity = passage
    step, dur, level = quantize(onset, duration, velocity)
    return features(step, dur, pitch, level)


def composer_example(data, rng, label, augment=True, seconds=None):
    seconds = seconds or rng.uniform(10, 30)
    while True:
        i = data.pick(rng, label)
        passage = data.cut(rng, i, seconds)
        if len(passage[0]) >= 16:
            break
    if augment:
        passage = change(rng, passage, 6, 0.3, 20)
    x = to_features(passage)
    if augment and rng.random() < 0.5:
        x[:, 4] = np.where(x[:, 0] > 0, NO_VELOCITY + 1, 0)
    return x, i


FIT_KINDS = ("blocks", "wrong", "hands")                  # "pitches" is kept for the test


def real_example(real, fake, rng, target, corrupted=0.2, seconds=None):
    """target 1: real passage. target 0: generated piece, or sometimes a real passage broken on purpose.

    Both sides have the same composers, the same share of piece beginnings, and the real side
    has the random changes that the generator saw in training.
    """
    seconds = seconds or rng.uniform(10, 30)
    while True:
        j = int(rng.choice(fake.rows))
        start = rng.uniform(0, 45 - seconds)
        broken = target == 0 and rng.random() < corrupted
        if target == 1 or broken:
            cut = lambda: change(rng, real.cut(rng, real.pick_natural(rng, fake.label[j]), seconds,
                                              start if fake.from_bos[j] else None), 5, 0.2, 10)
            passage = cut()
            if broken and len(passage[0]) >= 16:
                kind = FIT_KINDS[rng.integers(len(FIT_KINDS))]
                passage = corrupt(rng, passage, kind, cut() if kind == "hands" else None)
        else:
            passage = fake.cut(rng, j, seconds, start)
        if len(passage[0]) >= 16:
            return to_features(passage)
