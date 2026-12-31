"""Train one of the two judges.

  python train.py composer                         who wrote this passage?
  python train.py real --fakes out/fakes-7M.npz    real recording or generated piece?
  python train.py composer --start ../model/runs/base-7M/step0096189.safetensors --lr 1.5e-4 --batch 32

With --start, the judge starts from a trained generator and not from nothing.

The kept weights are those of the best step on the development works, never seen in training.
"""
import argparse
import json
import math
import queue
import threading
import time
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten

import passages as P                      # first: it makes the folder ../model visible
import guard
from net import Config, Judge, from_generator, predict, save

p = argparse.ArgumentParser()
p.add_argument("task", choices=("composer", "real"))
p.add_argument("--fakes")
p.add_argument("--start", help="weights of a trained generator")
p.add_argument("--steps", type=int, default=12000)
p.add_argument("--batch", type=int, default=96)
p.add_argument("--lr", type=float, default=6e-4)
p.add_argument("--every", type=int, default=500)
p.add_argument("--dev", type=int, default=1920, help="number of development passages")
p.add_argument("--data", default=str(P.DATA))
p.add_argument("--out")
a = p.parse_args()
out = Path(a.out or f"out/{a.task}.safetensors")
out.parent.mkdir(parents=True, exist_ok=True)

guard.start()
mx.random.seed(0)
fit, dev = P.Real("fit", a.data), P.Real("dev", a.data)
n_classes = len(P.CLASSES)
if a.task == "real":
    fake_fit, fake_dev = P.Generated(a.fakes, "fit"), P.Generated(a.fakes, "dev")


def make(rng, n, part):
    if a.task == "composer":
        data = fit if part == "fit" else dev
        y = np.arange(n) % n_classes if part == "dev" else rng.integers(n_classes, size=n)
        x = [P.composer_example(data, rng, int(c), augment=part == "fit")[0] for c in y]
    else:
        real, fake = (fit, fake_fit) if part == "fit" else (dev, fake_dev)
        y = np.arange(n) % 2
        x = [P.real_example(real, fake, rng, int(t)) for t in y]
    return np.stack(x), y.astype(np.int32)


def feed(q, worker):
    rng = np.random.default_rng([1, worker])
    try:
        while True:
            x, y = make(rng, a.batch, "fit")
            q.put((model.prepare(x), y))
    except Exception as error:                             # do not leave the main loop waiting
        q.put(error)


outputs = n_classes if a.task == "composer" else 2
if a.start:
    model, config = from_generator(a.start, outputs)
else:
    config = Config(outputs=outputs)
    model = Judge(config)
print(f"{a.task}: {sum(v.size for _, v in tree_flatten(model.parameters())) / 1e6:.2f}M parameters, "
      f"{len(fit.rows)} recordings to fit, {len(dev.rows)} for development", flush=True)
x_dev, y_dev = make(np.random.default_rng(0), a.dev, "dev")
opt = optim.AdamW(learning_rate=a.lr, weight_decay=0.05)
state = [model.state, opt.state, mx.random.state]


def loss_fn(model, x, y):
    return nn.losses.cross_entropy(model(x), y, label_smoothing=0.05).mean()


@partial(mx.compile, inputs=state, outputs=state)
def step(x, y):
    loss, grads = nn.value_and_grad(model, loss_fn)(model, x, y)
    grads, _ = optim.clip_grad_norm(grads, 1.0)
    opt.update(model, grads)
    return loss


q = queue.Queue(8)
for w in range(3):
    threading.Thread(target=feed, args=(q, w), daemon=True).start()
best, losses, t0 = math.inf, [], time.time()
model.train()
for i in range(1, a.steps + 1):
    opt.learning_rate = a.lr * min(1, i / 300) * (0.02 + 0.98 * (1 + math.cos(math.pi * i / a.steps)) / 2)
    item = q.get()
    if isinstance(item, Exception):
        raise item
    loss = step(mx.array(item[0]), mx.array(item[1]))
    mx.eval(loss, state)
    losses.append(loss.item())
    assert math.isfinite(losses[-1]), f"loss is {losses[-1]} at step {i}"
    if i % a.every == 0 or i == a.steps:
        model.eval()
        prob = predict(model, x_dev)
        model.train()
        dev_loss = float(-np.log(np.maximum(prob[np.arange(len(y_dev)), y_dev], 1e-9)).mean())
        accuracy = float((prob.argmax(1) == y_dev).mean())
        line = {"step": i, "train_loss": round(float(np.mean(losses[-a.every:])), 4), "dev_loss": round(dev_loss, 4),
                "dev_accuracy": round(accuracy, 4), "steps_per_s": round(i / (time.time() - t0), 1),
                "memory_gb": round(guard.peak["process_gb"], 1)}
        if dev_loss < best:
            best, line["kept"] = dev_loss, True
            # One temperature for the whole judge, so that 70% means right 7 times out of 10.
            logits = np.log(np.maximum(prob, 1e-9))
            fits = {}
            for t in np.arange(0.5, 2.55, 0.05):
                z = logits / t
                z = z - np.log(np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True)) - z.max(1, keepdims=True)
                fits[float(t)] = -z[np.arange(len(y_dev)), y_dev].mean()
            save(model, config, out, task=a.task, temperature=min(fits, key=fits.get), step=i,
                 classes=P.CLASSES if a.task == "composer" else ["generated", "real"])
        print(json.dumps(line), flush=True)
