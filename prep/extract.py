"""Steps 1 and 2: list the performances, read every MIDI file once, and measure it.

Output in <out>/work/: all.<field>.bin (all notes), catalog.csv (one row per performance).
"""

import hashlib
import re

import numpy as np
import pandas as pd

from config import ASAP_CSV, FIELDS, MAESTRO, PIANOCORE, PIANOCORE_MIDI
from notes import read_midi
from util import chunks, parallel

COLUMNS = ["id", "source", "path", "composer", "composition", "movement", "quality", "split"]


def pianocore_rows():
    meta = pd.read_csv(PIANOCORE / "metadata.csv", low_memory=False)
    meta = meta[meta.tier_b]
    return pd.DataFrame(
        {
            "id": meta.id,
            "source": "PianoCoRe/" + meta.performance_dataset,
            "path": [str(PIANOCORE_MIDI / p) for p in meta.performance_midi_path],
            "composer": meta.composer,
            "composition": meta.composition,
            "movement": meta.movement.fillna(""),
            "quality": meta.quality_label,
            "split": meta.split,
        }
    )


def maestro_rows():
    """MAESTRO files that no ASAP performance links to. ASAP is already in PianoCoRe."""
    meta = pd.read_csv(MAESTRO / "maestro-v3.0.0.csv")
    links = pd.read_csv(ASAP_CSV).maestro_midi_performance.dropna()
    linked = {link.removeprefix("{maestro}/") for link in links}
    missing = linked - set(meta.midi_filename)
    print(f"MAESTRO: {len(meta)} files, {len(linked)} linked by ASAP, {len(missing)} links without a file")
    meta = meta[~meta.midi_filename.isin(linked)]
    return pd.DataFrame(
        {
            "id": ["MAESTRO_" + re.sub(r"\.midi?$", "", f) for f in meta.midi_filename],
            "source": "MAESTRO",
            "path": [str(MAESTRO / f) for f in meta.midi_filename],
            "composer": meta.canonical_composer,
            "composition": meta.canonical_title,
            "movement": "",
            "quality": "recorded",
            "split": "",  # splits.py sets it
        }
    )


def read_chunk(paths):
    notes, stats = [], []
    for path in paths:
        try:
            n, s = read_midi(path)
            s["hash"] = hashlib.sha256(b"".join(n[k].tobytes() for k in FIELDS)).hexdigest()[:24]
        except Exception as e:  # an unreadable file is a result, not a crash
            n = {k: np.empty(0, t) for k, t in FIELDS.items()}
            s = {"raw_notes": 0, "notes": 0, "error": f"{type(e).__name__}: {e}"[:120]}
        notes.append(n)
        stats.append(s)
    return {k: np.concatenate([n[k] for n in notes]) for k in FIELDS}, stats


def extract(out, limit=None):
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    rows = pd.concat([pianocore_rows(), maestro_rows()], ignore_index=True)[COLUMNS]
    if limit:
        rows = limit(rows).reset_index(drop=True)
    files = {k: open(work / f"all.{k}.bin", "wb") for k in FIELDS}
    stats = []
    jobs = [rows.path[a:b].tolist() for a, b in chunks(len(rows), 500)]
    for i, (notes, s) in enumerate(parallel(read_chunk, jobs)):
        for k in FIELDS:
            notes[k].tofile(files[k])
        stats += s
        if i % 50 == 0:
            print(f"read {len(stats)}/{len(rows)}", flush=True)
    for f in files.values():
        f.close()
    rows = pd.concat([rows, pd.DataFrame(stats)], axis=1)
    if "error" not in rows:
        rows["error"] = np.nan
    rows["start"] = rows.notes.cumsum() - rows.notes
    rows.to_csv(work / "catalog.csv", index=False)
    return rows


def load_all(out):
    """All notes of catalog.csv as memory-mapped arrays: row r uses [start : start + notes]."""
    return {k: np.memmap(out / f"work/all.{k}.bin", dtype=t, mode="r") for k, t in FIELDS.items()}
