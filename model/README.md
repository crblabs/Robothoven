# Small piano model (MLX)

A causal transformer that writes piano MIDI note by note, 3 tokens per note.

```
pip install -r requirements.txt
python check_model.py                                   # every variant is causal and cache-safe
python test_data.py ../data/prepared                    # checks the tokens and the augmentation
python train.py --size 7M --seconds 480 --save out/7M.safetensors
python generate.py out/7M.safetensors --n 3             # writes 30-second MIDI files
```

The default data is `../data/prepared` (PianoCoRe and MAESTRO). `data.py` turns the notes into
tokens during training, with random changes of key, tempo and loudness. The weights made before
`data.py` existed do not work with `generate.py`, because they hold no list of composers.

The night run is `python train.py --size 22M --seconds 36000 --run base-22M`.

To experiment, change parts on the command line, for example
`--set ffn=gelu position=learned qk_norm=False`. Each run adds a line to `results.jsonl`,
with its speed and its validation loss. New parts go in the tables of `model.py`.

Runs use a fixed time. For a fair comparison of two architectures, keep the size, context,
batch and duration the same.

## Follow a long run

```
python train.py --size 22M --seconds 36000 --run base-22M            # start: 10 hours of training
python train.py --size 22M --seconds 36000 --run base-22M --resume   # continue after a stop
trackio show --project beethoven                                     # curves and audio, on this Mac only
trackio show --project beethoven --host 0.0.0.0                      # also from a phone on the same Wi-Fi
```

With `--host 0.0.0.0`, anyone on that network can open the page. Checkpoints and MIDI samples
go to `runs/<name>/`.

`python night.py` does the same for the 7M model (5 hours), and resumes the run after a crash. Its
output goes to `runs/base-7M.log`. It does not start again by itself after a restart of the Mac.

## Try the model

```
python app.py                                           # then open http://127.0.0.1:8000
```

The page plays new 30-second pieces with the newest checkpoint of `runs/`, also during a training.
Each piece stays in `pieces/` as MIDI. The piano sounds in `piano/` are the Salamander Grand Piano
by Alexander Holm, CC BY 3.0.
