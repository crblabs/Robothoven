# Small piano model (MLX)

A causal transformer that writes piano MIDI note by note, 3 tokens per note.

```
pip install -r requirements.txt
python check_model.py                                   # every variant is causal and cache-safe
python prepare.py ../data/maestro-v3/unpacked/maestro-v3.0.0 tokens
python train.py --size 7M --seconds 480 --save out/7M.safetensors
python generate.py out/7M.safetensors --n 3             # writes 30-second MIDI files
```

## Follow a long run

```
python train.py --size 22M --seconds 36000 --run base-22M
trackio show --project beethoven                        # on this Mac
trackio show --project beethoven --host 0.0.0.0         # also from a phone on the same Wi-Fi
```

The dashboard shows the curves, and the same three seeds rendered as audio at each evaluation.
The preview sound is rough: open the MIDI files of `runs/<name>/` in a virtual piano to judge them.
With `--host 0.0.0.0`, anyone on the same network can open the dashboard.

## Experiment

To experiment, change parts on the command line, for example
`--set ffn=gelu position=learned qk_norm=False`. Each run adds a line to `results.jsonl`,
with its speed and its validation loss. New parts go in the tables of `model.py`.

Runs use a fixed time. For a fair comparison of two architectures, keep the size, context,
batch and duration the same.
