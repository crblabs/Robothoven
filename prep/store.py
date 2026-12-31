"""Step 5: write the final note arrays, one set of files for each split."""

import numpy as np
import pandas as pd

from config import BEETHOVEN, FIELDS
from extract import load_all

COLUMNS = ["id", "source", "path", "composer", "composition", "movement", "title", "seconds", "notes", "quality"]
SPLITS = ("train", "val", "test")


def write_store(cat, out):
    used = cat[cat["drop"] == ""].sort_values(["composer", "composition", "movement", "id"]).copy()
    composers = sorted(used.composer.unique())
    used["composer_id"] = used.composer.map({c: i for i, c in enumerate(composers)})
    used["movement_id"] = pd.factorize(used.work + " / " + used.movement)[0]
    pd.DataFrame({"composer_id": range(len(composers)), "composer": composers}).to_csv(
        out / "composers.csv", index=False
    )
    notes = load_all(out)
    for split in SPLITS:
        rows = used[used.split == split]
        ends = np.cumsum(rows.notes.to_numpy(np.int64))
        np.save(out / f"{split}.offsets.npy", np.append(0, ends))
        for name in ("composer", "movement"):
            np.save(out / f"{split}.{name}.npy", rows[f"{name}_id"].to_numpy(np.int32))
        for k, dtype in FIELDS.items():
            shape = (int(ends[-1]) if len(ends) else 0,)
            target = np.lib.format.open_memmap(out / f"{split}.{k}.npy", "w+", dtype=dtype, shape=shape)
            for a, n, end in zip(rows.start, rows.notes, ends, strict=True):
                target[end - n : end] = notes[k][a : a + n]
            target.flush()
        manifest = rows[COLUMNS].assign(
            split=split, composer_id=rows.composer_id, movement_id=rows.movement_id, hash=rows.hash
        )
        manifest.reset_index(drop=True).to_csv(out / f"{split}.csv", index_label="row")
        is_beethoven = (rows.composer == BEETHOVEN).to_numpy()
        if split == "train":
            np.save(out / "train.beethoven.npy", np.flatnonzero(is_beethoven).astype(np.int32))
        print(f"{split}: {len(rows)} performances, {rows.notes.sum():,} notes", flush=True)
    dropped = cat[cat["drop"] != ""]
    dropped[["id", "source", "path", "work", "movement", "split", "drop"]].to_csv(out / "dropped.csv", index=False)
