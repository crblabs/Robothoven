"""Paths and thresholds. Change values here, then run build.py again."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
PIANOCORE = DATA / "pianocore"
PIANOCORE_MIDI = PIANOCORE / "unpacked-PianoCoRe-1.0-raw-midi/PianoCoRe/raw"
MAESTRO = DATA / "maestro-v3/unpacked/maestro-v3.0.0"
ASAP_CSV = DATA / "asap/asap-dataset/metadata.csv"
OUT = DATA / "prepared"

SEED = 20261230
WORKERS = 12  # this Mac has 18 cores: leave some free
LIMIT_GB = 12  # memory of the build and all its workers together, see guard.py

# One note = 8 bytes, in four parallel arrays. Times are in milliseconds.
FIELDS = {"onset": "uint32", "duration": "uint16", "pitch": "uint8", "velocity": "uint8"}

PITCH_MIN, PITCH_MAX = 21, 108  # the 88 piano keys

BEETHOVEN = "Beethoven,_Ludwig_van"

# Quality limits. A performance outside them is dropped.
MIN_NOTES = 100
MIN_VELOCITIES = 5  # fewer different velocities: the dynamics are missing
MAX_KEY_S = 30  # a key pressed longer than this: a note that never ends
MAX_P99_S = 30  # 1% of the notes sound longer than this: the pedal is stuck
MAX_GAP_S = 60  # silence between two notes

# Two performances with at least this many shared fingerprints play the same music.
# Unrelated works almost never go above 20 to 30. See fingerprint.py.
SAME_MUSIC = 40

# Validation set
VAL_SHARE = 0.02  # part of the train works
VAL_SONATAS, VAL_OTHER_BEETHOVEN = 3, 2
VAL_MAX_PERFORMANCES = 1000  # a larger work would take too much from train
FAMOUS = ["Pathétique", "Moonlight", "Waldstein", "Appassionata", "Für_Elise"]  # always stay in train

# Works removed by hand. The reasons are in data/prepared/README.md.
EXCLUDED_WORKS = [
    "Pachelbel,_Johann / Minuet_in_G_major,_P.367",  # one file, and it is the Pezold minuet of train
    "Busoni,_Ferruccio / An_die_Jugend,_BV_254",  # one file, and it quotes Bach, Mozart and Busoni works
]
