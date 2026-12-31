"""Piano MIDI <-> tokens. 3 tokens per note: (pitch, velocity), onset, duration.

Onsets are absolute inside 5 s segments, in 10 ms steps. SEG starts each new segment.
The sustain pedal is folded into note durations.
"""
import mido
import numpy as np

PAD, BOS, EOS, SEG = 0, 1, 2, 3
N_COMPOSERS = 60                       # ids 4..63; 4 = unknown composer
COMPOSER0 = 4
N_VEL, VEL_STEP = 12, 11               # 12 velocity bins
NOTE0 = COMPOSER0 + N_COMPOSERS        # 88 pitches x 12 velocities
ONSET0 = NOTE0 + 88 * N_VEL
DUR0 = ONSET0 + 500                    # onset steps 0..499
VOCAB = DUR0 + 500                     # durations 1..500 steps (10 ms to 5 s)


def read_notes(path):
    """Return a sorted list of (onset_s, duration_s, pitch, velocity)."""
    t, pedal, held, sustained, notes = 0.0, False, {}, {}, []

    def close(pitch, end, store):
        start, vel = store.pop(pitch)
        notes.append((start, max(end - start, 0.01), pitch, vel))

    for msg in mido.MidiFile(path):
        t += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            for store in (held, sustained):
                if msg.note in store:
                    close(msg.note, t, store)
            held[msg.note] = (t, msg.velocity)
        elif msg.type in ("note_off", "note_on"):
            if msg.note in held:
                if pedal:
                    sustained[msg.note] = held.pop(msg.note)
                else:
                    close(msg.note, t, held)
        elif msg.type == "control_change" and msg.control == 64:
            pedal = msg.value >= 64
            if not pedal:
                for pitch in list(sustained):
                    close(pitch, t, sustained)
    for store in (held, sustained):
        for pitch in list(store):
            close(pitch, t, store)
    return sorted(n for n in notes if 21 <= n[2] <= 108)


def encode(notes, composer=COMPOSER0):
    out, seg = [BOS, composer], 0
    first = notes[0][0] if notes else 0.0
    for start, dur, pitch, vel in notes:
        step = round((start - first) * 100)
        while step // 500 > seg:
            out.append(SEG)
            seg += 1
        out += [NOTE0 + (pitch - 21) * N_VEL + min(vel // VEL_STEP, N_VEL - 1),
                ONSET0 + step % 500,
                DUR0 + min(max(round(dur * 100), 1), 500) - 1]
    return np.array(out + [EOS], dtype=np.uint16)


def decode(tokens):
    notes, seg, i, tokens = [], 0, 0, [int(x) for x in tokens]
    while i < len(tokens):
        x = tokens[i]
        if x == EOS:
            break
        if x == SEG:
            seg += 1
        elif (NOTE0 <= x < ONSET0 and i + 2 < len(tokens)
              and ONSET0 <= tokens[i + 1] < DUR0 <= tokens[i + 2] < VOCAB):
            pitch, vel = divmod(x - NOTE0, N_VEL)
            notes.append((seg * 5 + (tokens[i + 1] - ONSET0) / 100,
                          (tokens[i + 2] - DUR0 + 1) / 100, pitch + 21, vel * VEL_STEP + 5))
            i += 2
        i += 1
    return notes


def write_midi(notes, path):
    events = []
    for start, dur, pitch, vel in notes:
        events += [(start, 1, pitch, vel), (start + dur, 0, pitch, 0)]
    events.sort()
    mid = mido.MidiFile(ticks_per_beat=500)      # default tempo: 1 tick = 1 ms
    track = mido.MidiTrack()
    mid.tracks.append(track)
    now = 0
    for t, on, pitch, vel in events:
        tick = round(t * 1000)
        track.append(mido.Message("note_on" if on else "note_off", note=pitch,
                                  velocity=vel, time=tick - now))
        now = tick
    mid.save(path)
