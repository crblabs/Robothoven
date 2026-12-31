"""MAESTRO -> data .npy files. Splits follow MAESTRO's own split (no piece crosses it)."""
import csv
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from tokenizer import COMPOSER0, N_COMPOSERS, encode, read_notes


def job(args):
    path, composer = args
    return encode(read_notes(path), composer)


if __name__ == "__main__":
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else None
    out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(root / "maestro-v3.0.0.csv", encoding="utf-8")))
    names = sorted({r["canonical_composer"] for r in rows})
    ids = {n: COMPOSER0 + 1 + i for i, n in enumerate(names[:N_COMPOSERS - 1])}
    (out / "composers.json").write_text(json.dumps(ids, ensure_ascii=False, indent=1))
    with Pool() as pool:
        for split in ("train", "validation"):
            jobs = [(str(root / r["midi_filename"]), ids.get(r["canonical_composer"], COMPOSER0))
                    for r in rows if r["split"] == split][:limit]
            data = np.concatenate(pool.map(job, jobs, chunksize=8))
            np.save(out / f"{split}.npy", data)
            print(f"{split}: {len(jobs)} files, {len(data):,} tokens")
