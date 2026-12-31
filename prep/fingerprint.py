"""Recognize a work from its notes, in any key and at any tempo.

Notes that start together form one chord. The top notes of the chords make one line, and the bass
notes another. A fingerprint is a run of N intervals in one of these lines. Two performances of the
same work share many fingerprints. Different works share almost none.
"""

import numpy as np

from extract import load_all
from util import chunks, parallel

N = 12  # intervals in one fingerprint, so 13 chords in a row
CHORD_MS = 35  # a longer gap starts a new chord
MIN_DISTINCT = 5  # different intervals needed: ignores scales, trills and simple arpeggios
MAX_WORKS = 4  # a fingerprint found in more works than this says nothing
_rng = np.random.default_rng(0)
WEIGHTS = _rng.integers(1, 2**63, N, dtype=np.uint64) | np.uint64(1)


def fingerprints(onset, pitch):
    """Distinct fingerprints of one performance, sorted. Input is sorted by onset."""
    first = np.append(True, np.diff(onset.astype(np.int64)) > CHORD_MS)
    begin = np.flatnonzero(first)
    out = []
    for line in (np.maximum.reduceat(pitch, begin), np.minimum.reduceat(pitch, begin)):
        steps = np.diff(line.astype(np.int64))
        if len(steps) < N:
            continue
        runs = np.lib.stride_tricks.sliding_window_view(steps, N)
        ordered = np.sort(runs, axis=1)
        distinct = 1 + (ordered[:, 1:] != ordered[:, :-1]).sum(axis=1)
        runs = runs[distinct >= MIN_DISTINCT]
        out.append(((runs + 128).astype(np.uint64) * WEIGHTS).sum(axis=1, dtype=np.uint64))
    return np.unique(np.concatenate(out)) if out else np.empty(0, np.uint64)


def _hash_rows(job):
    out, rows = job
    notes = load_all(out)
    return [fingerprints(notes["onset"][a:b], notes["pitch"][a:b]) for a, b in rows]


def _spans(cat):
    return list(zip(cat.start.tolist(), (cat.start + cat.notes).tolist(), strict=True))


def build_index(cat, out, per_movement=8, min_support=2):
    """Write a sorted table fingerprint -> work, from a few performances of every movement.

    `cat` needs the columns work_id, movement_id, start, notes.
    """
    pick = cat.groupby("movement_id").sample(frac=1, random_state=0).groupby("movement_id").head(per_movement)
    spans = _spans(pick)
    jobs = [(out, spans[a:b]) for a, b in chunks(len(spans), 200)]
    hashes = [h for part in parallel(_hash_rows, jobs) for h in part]
    works = np.repeat(pick.work_id.to_numpy(np.int32), [len(h) for h in hashes])
    keys = np.concatenate(hashes)
    order = np.lexsort((works, keys))
    keys, works = keys[order], works[order]
    first = np.flatnonzero(np.append(True, (keys[1:] != keys[:-1]) | (works[1:] != works[:-1])))
    support = np.diff(np.append(first, len(keys)))  # performances of the work with this fingerprint
    keys, works = keys[first], works[first]
    # One performance can hold an encore or a wrong label, so ask for min_support when the work has three or more.
    size = np.bincount(pick.work_id, minlength=works.max() + 1)
    sure = support >= np.where(size[works] >= 3, min_support, 1)
    keys, works = keys[sure], works[sure]
    _, inverse, count = np.unique(keys, return_inverse=True, return_counts=True)
    rare = count[inverse] <= MAX_WORKS
    np.save(out / "work/index.keys.npy", keys[rare])
    np.save(out / "work/index.works.npy", works[rare])
    print(f"index: {len(pick)} performances, {rare.sum():,} fingerprints", flush=True)
    return set(pick.index)


def _match_rows(job):
    out, rows, top = job
    keys = np.load(out / "work/index.keys.npy", mmap_mode="r")
    works = np.load(out / "work/index.works.npy", mmap_mode="r")
    result = []
    for prints in _hash_rows((out, rows)):
        a, b = np.searchsorted(keys, prints, "left"), np.searchsorted(keys, prints, "right")
        hits = np.concatenate([works[(a + i)[a + i < b]] for i in range(MAX_WORKS)] or [[]]) if len(prints) else []
        ids, n = np.unique(hits, return_counts=True)
        best = np.argsort(-n, kind="stable")[:top]
        result.append((len(prints), [(int(ids[i]), int(n[i])) for i in best]))
    return result


def match(cat, out, top=20):
    """For each row: (number of fingerprints, [(work_id, shared fingerprints), ...]) best first."""
    spans = _spans(cat)
    jobs = [(out, spans[a:b], top) for a, b in chunks(len(spans), 500)]
    return [r for part in parallel(_match_rows, jobs) for r in part]
