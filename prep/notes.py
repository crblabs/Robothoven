"""Read a MIDI file into note arrays, and write note arrays back to MIDI."""

import numpy as np
import symusic

from config import FIELDS, PITCH_MAX, PITCH_MIN

SUSTAIN = 64  # MIDI controller number of the sustain pedal


def fold_pedal(start, end, pitch, cc_time, cc_down):
    """Return the time when each note stops sounding (all times in ms).

    A key released while the pedal is down sounds until the pedal goes up.
    A note always stops when the same key is struck again.
    """
    end = end.copy()
    if len(cc_time):
        i = np.searchsorted(cc_time, end, side="right") - 1  # last pedal event before release
        held = (i >= 0) & cc_down[np.maximum(i, 0)]
        ups = cc_time[~cc_down]
        last = max(end.max(), cc_time[-1])  # used if the pedal never goes up again
        j = np.searchsorted(ups, end, side="right")
        next_up = np.append(ups, last)[j]
        end = np.where(held, np.maximum(next_up, end), end)
    order = np.lexsort((start, pitch))
    s, p = start[order], pitch[order]
    same = p[1:] == p[:-1]
    e = end[order]
    e[:-1] = np.where(same, np.minimum(e[:-1], s[1:]), e[:-1])
    end[order] = e
    return end


def read_midi(path):
    """Return (notes, stats). notes is a dict of arrays sorted by onset, then pitch.

    The first note starts at 0 ms.
    """
    score = symusic.Score(str(path)).to("second")
    tracks = [t for t in score.tracks if not t.is_drum and len(t.notes)]
    if not tracks:
        raise ValueError("no notes")
    raw = [t.notes.numpy() for t in tracks]
    start, dur = (np.concatenate([r[k] for r in raw]).astype(float) * 1000 for k in ("time", "duration"))
    pitch, vel = (np.concatenate([r[k] for r in raw]).astype(int) for k in ("pitch", "velocity"))
    n_read = len(pitch)
    piano = (pitch >= PITCH_MIN) & (pitch <= PITCH_MAX)
    start, dur, pitch, vel = start[piano], dur[piano], pitch[piano], vel[piano]
    if not len(pitch):
        raise ValueError("no notes in the piano range")
    cc = [(c.time * 1000, c.value >= 64) for t in tracks for c in t.controls if c.number == SUSTAIN]
    cc.sort(key=lambda c: c[0])
    cc_time = np.array([c[0] for c in cc], float)
    cc_down = np.array([c[1] for c in cc], bool)

    end = fold_pedal(start, start + dur, pitch, cc_time, cc_down)
    first = start.min()
    onset = np.rint(start - first).astype(np.int64)
    sound = np.rint(end - start).clip(1, 65535).astype(np.int64)

    # Same key at the same millisecond: keep one note, the loudest.
    order = np.lexsort((-vel, pitch, onset))
    o, p = onset[order], pitch[order]
    order = order[np.append(True, (o[1:] != o[:-1]) | (p[1:] != p[:-1]))]
    cols = {"onset": onset, "duration": sound, "pitch": pitch, "velocity": vel}
    notes = {k: cols[k][order].astype(t) for k, t in FIELDS.items()}

    gaps = np.diff(notes["onset"].astype(np.int64))
    stats = {
        "raw_notes": n_read,
        "notes": len(order),
        "seconds": round(float((notes["onset"].astype(np.int64) + notes["duration"]).max()) / 1000, 3),
        "max_key_s": round(float(dur.max()) / 1000, 2),  # longest key press, pedal ignored
        "long_keys": float((dur > 15000).mean()),
        "max_gap_s": round(float(gaps.max()) / 1000, 2) if len(gaps) else 0.0,
        "p99_sound_s": round(float(np.percentile(sound, 99)) / 1000, 2),
        "out_of_range": int((~piano).sum()),
        "n_velocities": len(np.unique(vel)),
        "pedal_events": len(cc),
        "tracks": len(tracks),
        "programs": "|".join(sorted({str(t.program) for t in tracks})),
    }
    return notes, stats


def write_midi(notes, path):
    """Write notes to a MIDI file, 1 tick = 1 ms. The sustain pedal is already in the durations."""
    score = symusic.Score(500)  # 500 ticks per beat at 120 bpm: 1 tick = 1 ms
    score.tempos.append(symusic.Tempo(0, 120))
    track = symusic.Track("piano", 0, False)
    start, duration, pitch, _ = (notes[k].astype(np.int64) for k in FIELDS)
    order = np.lexsort((start, pitch))
    s, p = start[order], pitch[order]
    touch = np.append((p[1:] == p[:-1]) & (s[:-1] + duration[order][:-1] == s[1:]), False)
    duration[order] -= touch  # 1 ms of silence before the same key again, so that readers pair the events well
    duration = np.maximum(duration, 1)
    columns = {**notes, "duration": duration}
    for o, d, p, v in zip(*(columns[k].tolist() for k in FIELDS), strict=True):
        track.notes.append(symusic.Note(o, d, p, v))
    score.tracks.append(track)
    score.dump_midi(str(path))
