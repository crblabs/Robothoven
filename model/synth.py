"""Rough piano sound for previews: decaying harmonics. Use a virtual piano for real listening."""
import numpy as np

RATE = 22050


def render(notes):
    """notes = [(onset_s, duration_s, pitch, velocity)] -> int16 mono audio."""
    out = np.zeros(int((max((s + d for s, d, _, _ in notes), default=0) + 1) * RATE), np.float32)
    for start, dur, pitch, vel in notes:
        freq, n = 440 * 2 ** ((pitch - 69) / 12), int((dur + 0.15) * RATE)
        t = np.arange(n, dtype=np.float32) / RATE
        wave = sum(np.sin(2 * np.pi * freq * h * t) * np.exp(-t * (1 + freq / 400) * h ** 0.7) / h ** 1.5
                   for h in range(1, 7) if freq * h < RATE / 2)
        wave *= np.minimum(1, t / 0.004) * np.clip((dur + 0.15 - t) / 0.15, 0, 1) * (vel / 127) ** 1.6
        i = int(start * RATE)
        out[i:i + n] += wave[:len(out) - i]
    return (out / max(np.abs(out).max(), 1e-6) * 30000).astype(np.int16)
