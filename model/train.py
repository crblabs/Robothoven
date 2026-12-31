"""Train for a fixed amount of training time, and follow the run.

  python train.py --size 7M --seconds 480 --save out/7M.safetensors      speed test
  python train.py --size 22M --seconds 36000 --run base-22M              tracked run
  python train.py --size 22M --seconds 36000 --run base-22M --resume     continue it
  trackio show --project beethoven                                       curves and audio

With --run, every --every seconds: validation loss (total, and per kind of token), three
samples with fixed seeds, and a checkpoint in runs/<name>/. Evaluation time does not count
in --seconds or in the speed. val/beethoven is the loss on Beethoven works never seen.
"""
import argparse
import json
import math
import time
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_map, tree_unflatten

import guard
from data import Notes, composer_tokens
from generate import compose
from model import SIZES, Model
from tokenizer import DUR0, NOTE0, ONSET0, write_midi

p = argparse.ArgumentParser()
p.add_argument("--data", default="../data/prepared")
p.add_argument("--cap", type=int, default=10, help="recordings of one movement per epoch")
p.add_argument("--size", choices=SIZES, default="7M")
p.add_argument("--context", type=int, default=2048)
p.add_argument("--batch", type=int, default=16)
p.add_argument("--seconds", type=float, default=480)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--set", nargs="*", default=[], metavar="part=value", help="e.g. ffn=gelu qk_norm=False")
p.add_argument("--save")
p.add_argument("--log", default="results.jsonl")
p.add_argument("--run", help="name of a tracked run")
p.add_argument("--every", type=float, default=900, help="seconds between two evaluations")
p.add_argument("--resume", action="store_true")
p.add_argument("--composer", default="Beethoven,_Ludwig_van", help="composer of the samples")
p.add_argument("--limit-gb", type=float, default=24, help="the run stops itself above this memory")
a = p.parse_args()
guard.start(limit_gb=a.limit_gb, cache_gb=2)

mx.random.seed(0)
composers = composer_tokens(a.data)
train = Notes(a.data, "train", composers, a.cap)
val = Notes(a.data, "val", composers, a.cap)
val_target = Notes(a.data, "val", composers, a.cap, only=a.composer)
tokens_per_epoch = train.notes_per_epoch * 3.05
changes = dict(s.split("=", 1) for s in a.set)
for key, value in changes.items():         # give each value the type of the default
    old = getattr(SIZES[a.size], key)
    changes[key] = value == "True" if isinstance(old, bool) else type(old)(value)
config = replace(SIZES[a.size], **changes)
model = Model(config)
params = model.parameters()
mx.eval(params)
n_params = sum(v.size for _, v in tree_flatten(params))
opt = optim.AdamW(learning_rate=a.lr, betas=[0.9, 0.95], weight_decay=0.05)
opt.init(params)
steps, trained = 0, 0.0                    # `trained` = seconds of training, without evaluation

folder = Path("runs") / a.run if a.run else None
if folder:
    folder.mkdir(parents=True, exist_ok=True)
    state_file = folder / "last.safetensors"
    if a.resume:
        saved, meta = mx.load(str(state_file), return_metadata=True)
        assert json.loads(meta["config"]) == asdict(config), "the saved run has another architecture"
        tree = tree_unflatten(list(saved.items()))
        params, opt.state = tree["params"], tree["opt"]
        steps, trained = int(meta["steps"]), float(meta["trained"])
    elif state_file.exists():
        raise SystemExit(f"{folder} exists: use --resume or another name")
    import trackio
    trackio.init(project="beethoven", name=a.run, resume="allow" if a.resume else "never",
                 config={**vars(a), **asdict(config), "params": n_params})


def token_losses(params, x):
    # Master weights stay in float32; the computation runs in bfloat16.
    model.update(tree_map(lambda w: w.astype(mx.bfloat16), params))
    logits, _ = model(x[:, :-1])
    return nn.losses.cross_entropy(logits.astype(mx.float32), x[:, 1:])


grad_fn = mx.value_and_grad(lambda params, x: token_losses(params, x).mean())


@partial(mx.compile, inputs=opt.state, outputs=opt.state)
def step(params, x):
    loss, grads = grad_fn(params, x)
    grads, norm = optim.clip_grad_norm(grads, 1.0)
    return loss, norm, opt.apply_gradients(grads, params)


def validate():
    """Always the same windows of unseen works: 64 of all composers, 32 of the target one."""
    def run(data, n):
        x = data.batch(0, n, a.context + 1)
        l = [np.array(token_losses(params, mx.array(x[i:i + 4]))) for i in range(0, n, 4)]
        return np.concatenate(l), x[:, 1:]

    l, t = run(val, 64)
    return {"val/loss": float(l.mean()), "val/beethoven": float(run(val_target, 32)[0].mean()),
            "val/note": float(l[(t >= NOTE0) & (t < ONSET0)].mean()),
            "val/onset": float(l[(t >= ONSET0) & (t < DUR0)].mean()),
            "val/duration": float(l[t >= DUR0].mean())}


def save_state(path):
    tree = {"params": params, "opt": opt.state}
    tmp = path.with_name("tmp.safetensors")       # a crash while saving keeps the previous file
    mx.save_safetensors(str(tmp), dict(tree_flatten(tree)),
                        {"config": json.dumps(asdict(config)), "steps": str(steps), "trained": str(trained)})
    tmp.replace(path)


def save_weights(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(path), dict(tree_flatten(params)), {"config": json.dumps(asdict(config)),
                         "composers": json.dumps({name: token for name, (_, token) in composers.items()})})


def evaluate():
    from synth import RATE, render
    metrics = validate()
    print(f"  validation {metrics['val/loss']:.3f}", flush=True)
    model.update(params)
    for seed in range(3):                          # same seeds each time, to hear the progress
        notes = compose(model, composers[a.composer][1], seed)
        write_midi(notes, folder / f"step{steps:07d}_{seed + 1}.mid")
        if notes:
            metrics[f"sample/{seed + 1}"] = trackio.Audio(render(notes), sample_rate=RATE, caption=f"step {steps}")
    trackio.log(metrics, step=steps)
    save_state(state_file)
    save_weights(folder / f"step{steps:07d}.safetensors")


# The first steps include compilation, so they are excluded from the speed.
WARMUP_STEPS, times, first = 5, [], steps
evaluated, next_eval = -1, trained + a.every
print(f"{a.size}: {n_params / 1e6:.1f}M parameters, context {a.context}, batch {a.batch}, "
      f"{tokens_per_epoch / 1e6:.0f}M tokens per epoch", flush=True)
while trained < a.seconds or steps - first < WARMUP_STEPS + 2:
    t0 = time.perf_counter()
    lr = a.lr * min(1, (steps + 1) / 100) * (0.05 + 0.95 * (1 + math.cos(math.pi * min(trained / a.seconds, 1))) / 2)
    opt.learning_rate = lr
    x = mx.array(train.batch(steps + 1, a.batch, a.context + 1, augment=True))
    loss, norm, params = step(params, x)
    mx.eval(loss, norm, params, opt.state)
    times.append(time.perf_counter() - t0)
    trained, steps = trained + times[-1], steps + 1
    if not math.isfinite(loss.item()):
        if folder:
            trackio.alert("Training stopped", f"loss is {loss.item()} at step {steps}")
            trackio.finish()
        raise SystemExit(f"loss is {loss.item()} at step {steps}: stopped, the last checkpoint is intact")
    if steps % 50 == 0:
        speed = a.batch * a.context / np.mean(times[-50:])
        print(f"{trained:6.0f}s step {steps} loss {loss.item():.3f} {speed:,.0f} tok/s", flush=True)
        if folder:
            trackio.log({"train/loss": loss.item(), "train/grad_norm": norm.item(), "train/lr": lr,
                         "speed/tok_per_s": speed, "speed/memory_gb": guard.footprint_gb(),
                         "speed/hours": trained / 3600,
                         "speed/epoch": steps * a.batch * a.context / tokens_per_epoch}, step=steps)
    if folder and trained >= next_eval:
        evaluate()
        evaluated, next_eval = steps, next_eval + a.every

if folder:
    if steps != evaluated:
        evaluate()
    trackio.finish()
used = times[WARMUP_STEPS:]
half = max(len(used) // 2, 1)
speed = lambda ts: round(a.batch * a.context * len(ts) / sum(ts))
result = {"run": a.run, "size": a.size, "changes": changes, "params": n_params, "context": a.context, "batch": a.batch,
          "seconds": round(trained), "steps": steps, "tok_per_s": speed(used),
          "tok_per_s_first_half": speed(used[:half]), "tok_per_s_second_half": speed(used[-half:]),
          "train_loss": round(loss.item(), 3), **{k: round(v, 3) for k, v in validate().items()},
          "peak_memory_gb": round(mx.get_peak_memory() / 1e9, 1), "device": mx.device_info().get("device_name", ""),
          "mlx": mx.__version__}
print(json.dumps(result))
with open(a.log, "a") as f:
    f.write(json.dumps(result) + "\n")
if a.save:
    save_weights(a.save)
