# Robothoven

A small transformer that writes piano music note by note, and the site where it plays:
<https://robothoven.crblabs.com>. Personal, non-commercial project.

- `model/`: the model, its training code (MLX, for Apple silicon) and a local page to try it. See `model/README.md`.
- `model/web/`: the site, the WebAssembly engine that runs the model in the browser, and the Worker that receives votes.
- `robothoven/`: scripts for the artwork.

## What is not here

- **Datasets and prepared data.** Download MAESTRO v3 from <https://magenta.tensorflow.org/datasets/maestro>,
  then run `model/prepare.py`.
- **Trained weights, runs, logs and generated pieces.**
- **Keys and the Worker configuration.** The Worker needs a D1 database `DB` (`model/web/schema.sql`), a secret `KEY`
  and, if wanted, a rate limiter `LIMIT`.

The licences of the sounds, the font and the pictures are in `THIRD_PARTY.md`.
