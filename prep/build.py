"""Build the note store: python build.py [--trial]. --trial uses about 200 files, in data/prepared/trial/."""

import sys

import pandas as pd

from config import OUT
from extract import extract
from splits import make_splits
from store import write_store
from util import busy


def trial_rows(rows):
    """A few works with all roles: Beethoven train and test, a known leak, and some MAESTRO files."""
    names = ["Piano_Sonata_No.24_", "Piano_Sonata_No.8_in_C", "Piano_Sonata_No.27_", "7_Bagatelles,_Op.33", "BWV_147"]
    names += ["Piano_Sonata_No.10_in_G_major,_Op.14", "Rondo_a_capriccio", "Mazurkas,_Op.63", "Piano_Sonata_No.25_"]
    works = [rows[rows.composition.str.contains(n) & (rows.source != "MAESTRO")] for n in names]
    maestro = rows[rows.source == "MAESTRO"]
    beethoven = maestro[maestro.composer.str.contains("Beethoven")]
    return pd.concat([*[w.sample(20, random_state=0) for w in works], beethoven.head(12), maestro.head(12)])


def main():
    trial = "--trial" in sys.argv
    out = OUT / "trial" if trial else OUT
    out.mkdir(parents=True, exist_ok=True)
    with busy("build"):
        catalog = extract(out, trial_rows if trial else None)
        catalog = pd.read_csv(out / "work/catalog.csv", keep_default_na=False, low_memory=False)
        catalog = make_splits(catalog, out)
        write_store(catalog, out)
        catalog.to_csv(out / "work/catalog_final.csv", index=False)


if __name__ == "__main__":
    main()
