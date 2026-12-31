"""Score pieces: who does it sound like, and does it sound real?

  python score.py ../model/pieces/*.mid
  python score.py --composer "Chopin,_Frédéric" piece.mid

From Python: Scorer().score([notes, ...]) with notes = [(start_s, duration_s, pitch, velocity), ...]
"""
import argparse
import json

import numpy as np

import passages as P                      # first: it makes the folder ../model visible
import guard
from net import load, predict
from tokenizer import read_notes


class Scorer:
    def __init__(self, composer_file=P.HERE / "out/composer-v2.safetensors", real_file=P.HERE / "out/real-v2.safetensors"):
        self.composer, self.composer_meta = load(composer_file)
        self.real, self.real_meta = load(real_file)

    @staticmethod
    def views(notes):
        """The start, the middle and the end: 20 s each when the piece is long enough."""
        n = np.array(notes, dtype=np.float64).reshape(-1, 4)
        n[:, :2] *= 1000
        last, found = n[-1, 0], []
        for start in np.unique(np.linspace(0, max(last - 20000, 0), 3)):
            part = n[(n[:, 0] >= start) & (n[:, 0] < start + 20000)]
            if len(part) >= 16:
                found.append(P.to_features(tuple(part.T)))
        return found

    def score(self, pieces, target=P.BEETHOVEN):
        """Each result: style (probability of the target), real (probability), score = product of both."""
        views = [self.views(n) if len(n) >= 16 else [] for n in pieces]
        flat = [v for group in views for v in group]
        if not flat:
            return [{"style": 0.0, "real": 0.0, "score": 0.0, "closest": None} for _ in pieces]
        x = np.stack(flat)
        real = predict(self.real, x, self.real_meta["temperature"])[:, 1]
        # The composer judge does not look at loudness: it says more about the recording than the style.
        x = x.copy()
        x[:, :, 4] = np.where(x[:, :, 0] > 0, P.NO_VELOCITY + 1, 0)
        who = predict(self.composer, x, self.composer_meta["temperature"])
        out, at = [], 0
        for group in views:
            k = len(group)
            if not k:
                out.append({"style": 0.0, "real": 0.0, "score": 0.0, "closest": None})
                continue
            p, r = who[at:at + k].mean(0), float(real[at:at + k].mean())
            at += k
            out.append({"style": float(p[target]), "real": r, "score": float(p[target]) * r,
                        "closest": P.CLASSES[int(p.argmax())]})
        return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    p.add_argument("--composer", default="Beethoven,_Ludwig_van", choices=P.NAMED)
    p.add_argument("--json", action="store_true")
    a = p.parse_args()
    guard.start()
    results = Scorer().score([read_notes(f) for f in a.files], P.NAMED.index(a.composer))
    for r, f in sorted(zip(results, a.files), key=lambda t: -t[0]["score"]):
        print(json.dumps({"file": f, **r}, ensure_ascii=False) if a.json else
              f"score {r['score']:.0%}  style {r['style']:.0%}  real {r['real']:.0%}  closest {r['closest']}  {f}")
