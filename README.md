# Robothoven

![Portrait of Beethoven, half painting, half robot](robothoven/robothoven-portrait.png)

A small transformer that writes piano music note by note, and the site where it plays:
<https://robothoven.crblabs.com>. Personal, non-commercial project.

- `model/`: the model, its training code (MLX, for Apple silicon) and a local page to try it. See `model/README.md`.
- `model/web/`: the site, the WebAssembly engine that runs the model in the browser, and the Worker that receives votes.
- `prep/`: turns the datasets into the note store used for training: cleaning, duplicates, and train, validation and test splits.
- `judge/`: two small models that score a passage: who composed it, and is it real or generated? See `judge/README.md`.
- `robothoven/`: scripts for the artwork.

## What is not here

- **Datasets and prepared data.** See below how to make them again.
- **Trained weights, runs, logs and generated pieces.**
- **Keys and the real Worker configuration.** `model/web/wrangler.example.jsonc` shows what the Worker needs and how to deploy it.

## Train it

1. Download these datasets into `data/`, in the folders that `prep/config.py` names. All three are CC BY-NC-SA 4.0:
   [PianoCoRe 1.0](https://zenodo.org/records/19186016), [MAESTRO v3](https://magenta.tensorflow.org/datasets/maestro)
   and the metadata of [ASAP](https://github.com/fosfrancesco/asap-dataset).
2. Run `python build.py` in `prep/`. It writes `data/prepared/`, and stops if all its processes together pass 12 GB (`prep/guard.py`).
3. Run `python train.py` in `model/`. `model/README.md` has the commands. Every run starts with a memory limit (`model/guard.py`).

## Licence

The code of this project is under the [MIT licence](LICENSE). Work by others keeps its own licence: the piano sounds
(CC BY 3.0), the font (SIL Open Font License 1.1) and the 1820 painting (public domain). `THIRD_PARTY.md` has the list.
The datasets are not included and have their own licences, which forbid commercial use.

The portrait at the top is a montage made from Joseph Karl Stieler's painting of Beethoven (1820, public domain).
