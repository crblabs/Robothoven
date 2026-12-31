"""Write data/prepared/README.md with the counts of the last build. Run after build.py."""

import pandas as pd

import guard
from config import BEETHOVEN, OUT

TEXT = """# Prepared piano data

This folder holds piano performances as plain note arrays. It holds no tokens. The model code applies the
token format, the key, the tempo and the loudness when it reads the notes.

Sources: PianoCoRe 1.0 tier B, and the MAESTRO v3 files that PianoCoRe does not have through ASAP.
Both licenses forbid commercial use.

## Format

There is one set of files for each split: `train`, `val`, `test`. All arrays open with
`np.load(path, mmap_mode="r")`.

| File | Type | Content |
|---|---|---|
| `<split>.onset.npy` | uint32 | Start of the note in ms. The first note of each performance is at 0. |
| `<split>.duration.npy` | uint16 | Sounding time in ms, with the sustain pedal included. Maximum 65,535. |
| `<split>.pitch.npy` | uint8 | MIDI pitch, 21 to 108 |
| `<split>.velocity.npy` | uint8 | MIDI velocity, 1 to 127 |
| `<split>.offsets.npy` | int64 | Performance `i` uses the notes from `offsets[i]` to `offsets[i + 1]`. |
| `<split>.movement.npy` | int32 | Movement number of each performance, for the limit per movement |
| `<split>.composer.npy` | int32 | Composer number of each performance. `composers.csv` gives the names. |
| `<split>.csv` | | One line per performance, in the same order as the arrays |
| `train.beethoven.npy` | int32 | Rows of `train` that are by Beethoven, for fine-tuning |

Notes are sorted by onset, then by pitch. A note sounds until the key and the pedal are up, or until the same
key is struck again. The pedal counts as down from controller value 64.

Other files: `dropped.csv` (each unused file and the reason), `leaks.csv` (each pair of works that shared
music across splits), `audit.csv` (weak matches that remain), `check/` (five MIDI files to listen to),
`work/` (intermediate files that `build.py` writes again), `trial/` (the test on about 200 files).

## Counts

{counts}

Beethoven only:

{beethoven}

Source of the performances:

{sources}

## Dropped files

{drops}

{range_notes} notes in {range_files} files were outside the 88 piano keys. They were removed, and the files stayed.

## Splits

A work is always in one split only. The test split is the test split of PianoCoRe. The validation split is
about 2% of the train works, chosen with a fixed seed. It leaves out the most famous Beethoven works and
works with more than 1,000 performances.

Beethoven in test: {test_works}.

Beethoven in validation: {val_works}.

The notes decide which work a MAESTRO file is, not its title. {mapped} files matched a PianoCoRe work, and
{new} files are works that PianoCoRe does not have. This found wrong titles in MAESTRO. For example, one
"Chopin" file is the Eroica Variations of Beethoven.

## Leak check

`fingerprint.py` compares runs of 12 intervals in the top line and in the bass line. Key and tempo do not
matter. Two files with 40 or more shared runs play the same music. For 99.7% of the Beethoven test files,
this method recognizes the correct work. Unrelated works almost never share more than 20 to 30 runs.

The main findings:

{moves}
- Seven files with the label of sonata No. 24 were the Pathétique sonata. They were removed from test.
- One file with the label of sonata No. 19 held the finale of the Moonlight sonata. It was removed from test.
- Train held copies of the chorale BWV 147 under another title. They were exact duplicates of test files.
- Recitals in train held encores from test works, for example the Ecossaises WoO 83 after the
  Hammerklavier sonata. They were removed from train.
- Two works were removed by hand. The Pachelbel minuet P.367 is one file, and it is the Pezold minuet of
  train. "An die Jugend" by Busoni is one file, and it quotes works by Bach and Mozart.

Limits:

- A quotation shorter than 13 chords is not found.
- `audit.csv` lists train files with 20 to 39 shared runs. The Beethoven cases that were examined are common
  formulas of the style, spread over many files.
- {weak} MAESTRO files matched no work, so only their titles were compared with the held-out works.
- A file with a wrong label inside train stays if its real work is also in train.

## Good to know

- Aria-MIDI gives most of the performances. A model transcribed them from audio, and they have only about 18
  different velocities. The other sources have 70 to 100.
- With a limit of 10 performances per movement, one epoch uses about 30,000 of the {train_n} train performances.
- An average performance has about 8.5 notes per second, so 30 seconds are about 256 notes.
- `NoteWindows` skips performances that are shorter than the window.
- 1% of the notes sound longer than 4.6 s, mostly because of the pedal. A tokenizer needs a maximum.

## Rebuild

The scripts are in `prep/`. A full build takes about three minutes with 12 processes. It waits while a
`train.py` process runs, and it keeps the file `.BUSY` here while it works.
It stops itself when its processes use more than 12 GB together (`guard.py`).

```bash
cd prep
uv venv --python 3.13 .venv && uv pip install -p .venv -r requirements.txt
.venv/bin/python build.py --trial   # about 200 files, in trial/
.venv/bin/python build.py
.venv/bin/python readme.py
.venv/bin/pytest -q
```

All limits are in `config.py`. `dataset.py` is a small loader with random windows.
"""


def table(rows, header):
    lines = ["| " + " | ".join(header) + " |", "|---" * len(header) + "|"]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def main():
    cat = pd.read_csv(OUT / "work/catalog_final.csv", keep_default_na=False, low_memory=False)
    used = cat[cat["drop"] == ""]
    dropped = cat[cat["drop"] != ""]
    leaks = pd.read_csv(OUT / "leaks.csv")
    maestro = used[used.source == "MAESTRO"]
    new = int((maestro.composition == maestro.title).sum())

    def counts(rows):
        parts = [(s, rows[rows.split == s]) for s in ("train", "val", "test")]
        return table(
            [
                (s, f"{len(p):,}", p.work.nunique(), f"{p.seconds.sum() / 3600:,.0f}", f"{p.notes.sum():,}")
                for s, p in parts
            ],
            ("Split", "Performances", "Works", "Hours", "Notes"),
        )

    def names(split):
        works = used[(used.split == split) & (used.composer == BEETHOVEN)].composition.unique()
        return ", ".join(w.replace(",_", " ").replace("_", " ") for w in sorted(works))

    moved = leaks[leaks.action.str.contains("moved")]
    moves = [
        f"- {m.work.replace('_', ' ')} is music of {m.held_out_work.replace('_', ' ')}. "
        f"The whole work moved to {m.action.split()[-1]}."
        for m in moved.itertuples()
    ]
    text = TEXT.format(
        counts=counts(used),
        beethoven=counts(used[used.composer == BEETHOVEN]),
        sources=table([(k, f"{v:,}") for k, v in used.source.value_counts().items()], ("Source", "Performances")),
        drops=table([(k, v) for k, v in dropped["drop"].value_counts().items()], ("Reason", "Files")),
        range_notes=f"{cat.out_of_range.replace('', 0).astype(float).sum():,.0f}",
        range_files=f"{(cat.out_of_range.replace('', 0).astype(float) > 0).sum():,}",
        test_works=names("test"),
        val_works=names("val"),
        mapped=len(maestro) - new,
        new=new,
        weak=new,
        moves="\n".join(moves),
        train_n=f"{(used.split == 'train').sum():,}",
    )
    (OUT / "README.md").write_text(text)


if __name__ == "__main__":
    guard.start(limit_gb=4)
    main()
