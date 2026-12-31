"""Tests of the note store. Run: .venv/bin/pytest -q (after build.py)"""

import re

import mido
import numpy as np
import pandas as pd
import pytest

from config import BEETHOVEN, FIELDS, OUT
from dataset import NoteWindows
from notes import fold_pedal, read_midi, write_midi

SPLITS = ("train", "val", "test")


def slow_read(path):
    """A second MIDI reader, written with other code (mido), to test read_midi. One event at a time."""
    pedal, down, ringing, out = False, {}, {}, []

    def stop(pitch, table):
        if pitch in table:
            start, vel = table.pop(pitch)
            out.append((start, now - start, pitch, vel))

    messages = list(mido.MidiFile(path))
    times = np.cumsum([m.time * 1000 for m in messages]).round(3)
    # At the same instant, the pedal moves before the keys. notes.py uses the same rule.
    for i in sorted(range(len(messages)), key=lambda i: (times[i], messages[i].type != "control_change", i)):
        msg, now = messages[i], times[i]
        if msg.type == "note_on" and msg.velocity:
            stop(msg.note, down)
            stop(msg.note, ringing)
            down[msg.note] = (now, msg.velocity)
        elif msg.type in ("note_on", "note_off") and msg.note in down:
            if pedal:
                ringing[msg.note] = down.pop(msg.note)
            else:
                stop(msg.note, down)
        elif msg.type == "control_change" and msg.control == 64:
            pedal = msg.value >= 64
            if not pedal:
                for pitch in list(ringing):
                    stop(pitch, ringing)
    for pitch in list(ringing):
        stop(pitch, ringing)
    out = [n for n in out if 21 <= n[2] <= 108]
    first = min(n[0] for n in out)
    return np.array(sorted((round(s - first), p, d, v) for s, d, p, v in out))


def stored(split, row):
    offsets = np.load(OUT / f"{split}.offsets.npy")
    part = slice(offsets[row], offsets[row + 1])
    return {k: np.load(OUT / f"{split}.{k}.npy", mmap_mode="r")[part] for k in FIELDS}


def sample_rows():
    """Five performances: one of each main source, plus a held-out Beethoven sonata."""
    train = pd.read_csv(OUT / "train.csv", low_memory=False)
    picks = [("train", train[train.source == s].sample(1, random_state=3)) for s in sorted(set(train.source))[:4]]
    test = pd.read_csv(OUT / "test.csv", low_memory=False)
    picks.append(
        ("test", test[test.composition.str.contains("No.32_in_C_minor", regex=False)].sample(1, random_state=3))
    )
    return [(split, p.fillna("").iloc[0]) for split, p in picks]


def test_fold_pedal():
    start, end = np.array([0.0, 100, 500]), np.array([50.0, 150, 600])
    pitch = np.array([60, 64, 60])
    # The pedal is down from 20 to 400 ms. Note 64 and the first 60 sound until 400.
    got = fold_pedal(start, end, pitch, np.array([20.0, 400]), np.array([True, False]))
    assert got.tolist() == [400, 400, 600]
    # The pedal stays down: the first 60 stops when the key is struck again.
    got = fold_pedal(start, end, pitch, np.array([20.0]), np.array([True]))
    assert got.tolist() == [500, 600, 600]


@pytest.mark.parametrize("i", range(5))
def test_midi_round_trip(i, request):
    split, row = sample_rows()[i]
    notes = stored(split, row.row)
    source = slow_read(row.path)
    assert len(source) == len(notes["onset"]) == row.notes
    source = source[np.lexsort((source[:, 1], source[:, 0]))]
    mine = np.stack([notes[k].astype(int) for k in ("onset", "pitch", "duration", "velocity")], axis=1)
    # Rounding can swap two notes that are 1 ms apart, so compare pitch by pitch.
    source, mine = (x[np.lexsort((x[:, 0], x[:, 1]))] for x in (source, mine))
    assert (source[:, 1] == mine[:, 1]).all() and (source[:, 3] == mine[:, 3]).all()
    assert abs(source[:, 0] - mine[:, 0]).max() <= 1
    assert abs(source[:, 2].clip(1, 65535) - mine[:, 2]).max() <= 2

    check = OUT / "check"
    check.mkdir(exist_ok=True)
    name = re.sub(r"[^\w.-]+", "_", f"{i + 1}_{row.composer}_{row.composition}_{row.movement}")[:90]
    write_midi(notes, check / f"{name}.mid")
    again, _ = read_midi(check / f"{name}.mid")
    for k in FIELDS:  # write_midi can shorten a note by 1 ms
        assert abs(again[k].astype(int) - notes[k]).max() <= (1 if k == "duration" else 0), k


@pytest.mark.parametrize("split", SPLITS)
def test_store(split):
    table = pd.read_csv(OUT / f"{split}.csv", low_memory=False)
    offsets = np.load(OUT / f"{split}.offsets.npy")
    notes = {k: np.load(OUT / f"{split}.{k}.npy", mmap_mode="r") for k in FIELDS}
    assert all(notes[k].dtype == t and len(notes[k]) == offsets[-1] for k, t in FIELDS.items())
    assert (np.diff(offsets) == table.notes).all()
    assert (np.load(OUT / f"{split}.composer.npy") == table.composer_id).all()
    assert (np.load(OUT / f"{split}.movement.npy") == table.movement_id).all()
    assert notes["pitch"].min() >= 21 and notes["pitch"].max() <= 108
    assert notes["velocity"].min() >= 1 and notes["duration"].min() >= 1
    key = np.asarray(notes["onset"]).astype(np.int64) * 128 + notes["pitch"]
    step = np.diff(key) > 0  # sorted by onset, then pitch, and no note twice
    step[offsets[1:-1] - 1] = True
    assert step.all()
    assert (notes["onset"][offsets[:-1]] == 0).all()


def test_splits_do_not_share():
    tables = {s: pd.read_csv(OUT / f"{s}.csv", low_memory=False) for s in SPLITS}
    works = {s: set(t.composer + " / " + t.composition) for s, t in tables.items()}
    hashes = pd.concat(tables.values()).hash
    assert not works["train"] & works["val"] and not works["train"] & works["test"]
    assert not works["val"] & works["test"]
    assert hashes.is_unique
    rows = np.load(OUT / "train.beethoven.npy")
    assert (tables["train"].composer[rows] == BEETHOVEN).all()
    assert len(rows) == (tables["train"].composer == BEETHOVEN).sum()


def test_loader():
    data = NoteWindows("val", 256, transpose=6, tempo=0.1, velocity=12)
    windows = data.epoch_windows(0)
    used = pd.Series(data.movement[np.unique(windows[:, 0])]).value_counts()
    assert used.max() <= 10
    batch = next(data.batches(32))
    assert batch["pitch"].shape == (32, 256)
    assert batch["pitch"].min() >= 21 and batch["pitch"].max() <= 108
    assert (batch["onset"][:, 0] == 0).all() and (np.diff(batch["onset"]) >= 0).all()
    assert batch["velocity"].min() >= 1 and batch["velocity"].max() <= 127
