"""Exam of the two judges on works never seen, and search for shortcuts. Writes out/report.json.

  python evaluate.py --fakes out/fakes-7M.npz --other out/fakes-61M.npz out/fakes-7M-early.npz
"""
import argparse
import json

import numpy as np

import passages as P                      # first: it makes the folder ../model visible
import guard
from net import load, predict

p = argparse.ArgumentParser()
p.add_argument("--fakes", required=True, help="the file used in training: only its test part is read")
p.add_argument("--other", nargs="*", default=[], help="pieces of other generators, never used in training")
p.add_argument("--data", default=str(P.DATA))
p.add_argument("--n", type=int, default=150, help="passages per composer")
p.add_argument("--composer", default="out/composer.safetensors")
p.add_argument("--real", default="out/real.safetensors")
p.add_argument("--out", default="out/report.json")
a = p.parse_args()
guard.start()
who, who_meta = load(a.composer)
real, real_meta = load(a.real)
test, fit = P.Real("test", a.data), P.Real("fit", a.data)
K, B = len(P.CLASSES), P.BEETHOVEN


def auc(score, positive):
    score, positive = np.asarray(score), np.asarray(positive, bool)
    if positive.all() or not positive.any():
        return None
    order = np.argsort(score, kind="stable")
    s, rank = score[order], np.empty(len(score))
    _, first, count = np.unique(s, return_index=True, return_counts=True)
    rank[order] = np.repeat(first + (count + 1) / 2, count)
    n = positive.sum()
    return float((rank[positive].sum() - n * (n + 1) / 2) / (n * (len(score) - n)))


def hide_loudness(x):
    x = x.copy()
    x[:, :, 4] = np.where(x[:, :, 0] > 0, P.NO_VELOCITY + 1, 0)
    return x


def style(x, loudness=False):
    return predict(who, x if loudness else hide_loudness(x), who_meta["temperature"])


def realness(x):
    return predict(real, x, real_meta["temperature"])[:, 1]


def simple(passage):
    """What a judge could use without understanding the music."""
    onset, duration, pitch, velocity = passage
    gap = np.diff(onset)
    return [len(onset) / max((onset[-1] - onset[0]) / 1000, 1), np.median(gap), np.percentile(gap, 90),
            (gap < 30).mean(), np.log(duration).mean(), np.log(duration).std(), pitch.mean(), pitch.std(),
            pitch.min(), pitch.max(), velocity.mean(), velocity.std(), len(np.unique(velocity)) / len(velocity)]


def passages(data, n, seconds, seed):
    rng, out = np.random.default_rng(seed), []
    for c in range(K):
        if not data.tree[c]:
            continue
        for _ in range(n):
            while True:
                i = data.pick(rng, c)
                cut = data.cut(rng, i, seconds)
                if len(cut[0]) >= 16:
                    break
            out.append((c, i, cut))
    label, row = np.array([o[0] for o in out]), np.array([o[1] for o in out])
    return label, row, [o[2] for o in out]


def by_work(correct, label, work):
    """Mean over works, then over composers: a famous work does not decide alone."""
    each = {c: np.mean([correct[(label == c) & (work == w)].mean() for w in np.unique(work[label == c])])
            for c in np.unique(label)}
    return float(np.mean(list(each.values()))), {P.CLASSES[c]: round(float(v), 3) for c, v in each.items()}


report = {"chance": round(1 / K, 3)}

# 1. Who wrote it?
for seconds in (10, 20, 30):
    label, row, cuts = passages(test, a.n, seconds, 10 + seconds)
    x = np.stack([P.to_features(c) for c in cuts])
    prob, work = style(x), test.work[row]
    right = prob.argmax(1) == label
    mean, each = by_work(right, label, work)
    result = {"accuracy": round(float(right.mean()), 3), "accuracy_by_work": round(mean, 3),
              "beethoven_auc": round(auc(prob[:, B], label == B), 3),
              "top3": round(float((np.argsort(-prob, 1)[:, :3] == label[:, None]).any(1).mean()), 3)}
    if seconds == 20:
        rng = np.random.default_rng(0)
        works = {c: np.unique(work[label == c]) for c in np.unique(label)}
        boot = []
        for _ in range(300):                               # uncertainty: other works could have been held out
            index = np.concatenate([np.flatnonzero(work == w) for ws in works.values() for w in rng.choice(ws, len(ws))])
            boot.append(auc(prob[index, B], label[index] == B))
        loud = style(x, loudness=True)
        aria = test.aria[row]
        table = np.zeros((K, K))
        np.add.at(table, (label, prob.argmax(1)), 1)
        confused = {P.CLASSES[c]: round(float(prob[label == c, B].mean()), 3) for c in np.unique(label)}
        density = np.array([simple(c)[0] for c in cuts])
        near = {}
        for q in range(4):
            low, high = np.quantile(density[label == B], [q / 4, (q + 1) / 4])
            at = (density >= low) & (density <= high)
            near[f"{low:.1f} to {high:.1f} notes per s"] = round(auc(prob[at, B], label[at] == B), 3)
        # Rivals from the same period: the hardest question.
        period = np.isin(label, [B] + [P.NAMED.index(n) for n in
                                       ("Haydn,_Joseph", "Mozart,_Wolfgang_Amadeus", "Schubert,_Franz")])
        # The reference made only of simple statistics.
        flabel, _, fcuts = passages(fit, 400, 20, 5)
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim
        fx, tx = np.array([simple(c) for c in fcuts]), np.array([simple(c) for c in cuts])
        mean_, std_ = fx.mean(0), fx.std(0) + 1e-6
        fx, tx = mx.array((fx - mean_) / std_, mx.float32), mx.array((tx - mean_) / std_, mx.float32)
        mx.random.seed(0)
        small = nn.Sequential(nn.Linear(fx.shape[1], 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, K))
        opt, fy = optim.AdamW(3e-3, weight_decay=0.01), mx.array(flabel)
        grad = nn.value_and_grad(small, lambda m, u, v: nn.losses.cross_entropy(m(u), v).mean())
        r2 = np.random.default_rng(1)
        for _ in range(1500):
            k = mx.array(r2.integers(len(flabel), size=512))
            _, g = grad(small, fx[k], fy[k])
            opt.update(small, g)
            mx.eval(small.parameters(), opt.state)
        small.eval()
        base = np.array(mx.softmax(small(tx), -1))
        result |= {
            "beethoven_auc_95": [round(float(v), 3) for v in np.percentile(boot, [2.5, 97.5])],
            "accuracy_each": each, "mean_beethoven_probability": confused,
            "beethoven_taken_for": {P.CLASSES[k]: int(table[B, k]) for k in np.argsort(-table[B])[:5]},
            "with_loudness": {"accuracy": round(float((loud.argmax(1) == label).mean()), 3),
                              "beethoven_auc": round(auc(loud[:, B], label == B), 3)},
            "simple_statistics_only": {"accuracy": round(float((base.argmax(1) == label).mean()), 3),
                                       "beethoven_auc": round(auc(base[:, B], label == B), 3)},
            "same_period_auc": round(auc(prob[period, B], label[period] == B), 3),
            "same_period_auc_simple": round(auc(base[period, B], label[period] == B), 3),
            "beethoven_auc_same_density": near,
            "by_source": {n: {"accuracy": round(float(right[m].mean()), 3), "beethoven_auc": round(auc(prob[m, B], label[m] == B), 3),
                              "mean_beethoven_probability_of_others": round(float(prob[m & (label != B), B].mean()), 3)}
                          for n, m in (("aria", aria), ("not_aria", ~aria))}}
        # The same Beethoven passages, broken on purpose. A judge of style should like them less.
        rng, beethoven = np.random.default_rng(3), [cuts[i] for i in np.flatnonzero(label == B)]
        broken = {"intact": beethoven, **{k: [P.corrupt(rng, c, k, beethoven[(i + 41) % len(beethoven)])
                  for i, c in enumerate(beethoven)] for k in ("blocks", "wrong", "hands", "pitches")}}
        report["broken_beethoven"] = {}
        for k, group in broken.items():
            bx = np.stack([P.to_features(c) for c in group])
            s, r = style(bx)[:, B], realness(bx)
            report["broken_beethoven"][k] = {"style": round(float(s.mean()), 3), "real": round(float(r.mean()), 3),
                                             "score": round(float((s * r).mean()), 3)}
        report["real_probability_by_source"] = {
            n: round(float(realness(x[m]).mean()), 3) for n, m in (("aria", aria), ("not_aria", ~aria))}
    report[f"composer_{seconds}s"] = result

# 2. Real or generated? Same composers and same kind of start on both sides.
report["real"] = {}
for file, part in [(a.fakes, "test")] + [(f, None) for f in a.other]:
    fake = P.Generated(file, part)
    for seconds in (10, 20, 30):
        rng = np.random.default_rng(seconds)
        xs = [np.stack([P.real_example(test, fake, rng, t, 0, seconds) for _ in range(600)]) for t in (0, 1)]
        r0, r1 = realness(xs[0]), realness(xs[1])
        report["real"][f"{file} {seconds}s"] = {
            "auc": round(auc(np.r_[r0, r1], np.r_[np.zeros(600), np.ones(600)]), 3),
            "accuracy": round(float(((r0 < 0.5).mean() + (r1 >= 0.5).mean()) / 2), 3),
            "generated_that_pass": round(float((r0 >= 0.5).mean()), 3)}
    # Does the composer judge hear the composer that was asked for?
    rng = np.random.default_rng(0)
    rows = fake.rows[:1500]
    prob = style(np.stack([P.to_features(fake.cut(rng, i, 30, 0)) for i in rows]))
    asked = fake.label[rows]
    hit = {"accuracy_vs_asked": round(float((prob.argmax(1) == asked).mean()), 3), "pieces": len(rows),
           "beethoven_auc": None if auc(prob[:, B], asked == B) is None else round(auc(prob[:, B], asked == B), 3),
           "beethoven_asked_mean_probability": round(float(prob[asked == B, B].mean()), 3)}
    hit["by_temperature"] = {str(t): round(float(prob[(asked == B) & (fake.temperature[rows] == t), B].mean()), 3)
                             for t in np.unique(fake.temperature[rows[asked == B]])}
    report["real"][f"{file} style"] = hit
with open(a.out, "w") as f:
    json.dump(report, f, indent=1, ensure_ascii=False)
print(json.dumps(report, indent=1, ensure_ascii=False))
