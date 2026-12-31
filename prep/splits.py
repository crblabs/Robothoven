"""Steps 2 to 4: drop bad files and duplicates, split by whole work, and remove leaks.

Every row keeps a `drop` reason. An empty reason means that the performance is used.
"""

import re

import numpy as np
import pandas as pd

import config as c
from extract import load_all
from fingerprint import build_index, match


def drop(cat, mask, reason, show=True):
    mask = mask & (cat["drop"] == "")
    cat.loc[mask, "drop"] = reason
    if show and mask.any():
        print(f"drop {mask.sum():6d}  {reason}", flush=True)


def set_ids(cat):
    cat["work"] = cat.composer + " / " + cat.composition
    cat["work_id"] = pd.factorize(cat.work)[0]
    cat["movement_id"] = pd.factorize(cat.work + " / " + cat.movement)[0]


def check_quality(cat):
    drop(cat, cat.error != "", "unreadable file")
    drop(cat, cat.notes < c.MIN_NOTES, f"fewer than {c.MIN_NOTES} notes")
    drop(cat, cat.max_key_s > c.MAX_KEY_S, f"a key held longer than {c.MAX_KEY_S} s")
    drop(cat, cat.p99_sound_s > c.MAX_P99_S, f"stuck pedal: 1% of notes longer than {c.MAX_P99_S} s")
    drop(cat, cat.max_gap_s > c.MAX_GAP_S, f"silence longer than {c.MAX_GAP_S} s")
    drop(cat, cat.n_velocities < c.MIN_VELOCITIES, f"fewer than {c.MIN_VELOCITIES} different velocities")


def drop_duplicates(cat, out):
    """Exact copies: keep the held-out copy first, then the PianoCoRe copy."""
    order = cat.assign(rank=cat.split.map({"test": 0, "train": 1, "": 2})).sort_values(["rank", "id"])
    order = order[order["drop"] == ""]
    drop(cat, cat.index.isin(order.index[order.duplicated("hash")]), "exact duplicate")

    # The same piano recording, cut in another way: equal runs of 16 (pitch, velocity) pairs.
    rows = cat[cat.source.isin(["PianoCoRe/ASAP", "MAESTRO"]) & (cat["drop"] == "")]
    notes, keys, owner = load_all(out), [], []
    weights = np.random.default_rng(1).integers(1, 2**63, 16, dtype=np.uint64) | np.uint64(1)
    for r in rows.itertuples():
        part = slice(r.start, r.start + r.notes)
        value = notes["pitch"][part].astype(np.uint64) * 128 + notes["velocity"][part]
        runs = np.lib.stride_tricks.sliding_window_view(value, 16)
        keys.append(np.unique((runs * weights).sum(axis=1, dtype=np.uint64)))
        owner.append(np.full(len(keys[-1]), r.Index))
    keys, owner = np.concatenate(keys), np.concatenate(owner)
    order = np.lexsort((owner, keys))  # PianoCoRe rows come first in the catalog
    keys, owner = keys[order], owner[order]
    same = np.flatnonzero(keys[1:] == keys[:-1])
    later, shared = np.unique(owner[same + 1], return_counts=True)
    copies = later[shared >= c.SAME_MUSIC]
    drop(cat, cat.index.isin(copies) & (cat.source == "MAESTRO"), "same recording as another file")


def catalogue_numbers(title):
    """Numbers after Op, K, BWV and similar, for example {'op36', 'k430'}."""
    found = re.findall(r"(op|bwv|woo|hob|kv?|s|d|l)[\s._:]*(?:[xvi]+:)?(\d+)", title.lower())
    return {a.replace("kv", "k") + b for a, b in found}


def map_maestro(cat, out):
    """Give each MAESTRO file the work name that PianoCoRe uses. The notes decide, not the title."""
    known = cat[(cat.source != "MAESTRO") & (cat["drop"] == "")]
    build_index(known, out)
    info = known.drop_duplicates("work_id").set_index("work_id")
    held = info[info.split == "test"]
    rows = cat[(cat.source == "MAESTRO") & (cat["drop"] == "")]
    cat["title"] = np.where(cat.source == "MAESTRO", cat.composition, "")
    names = {}
    unknown = []
    for i, (_, hits) in zip(rows.index, match(rows, out), strict=True):
        if hits and hits[0][1] >= c.SAME_MUSIC:
            work = info.loc[hits[0][0]]
            names.setdefault(rows.composer[i], []).append(work.composer)
            cat.loc[i, ["composer", "composition", "split"]] = [work.composer, work.composition, work.split]
        else:
            unknown.append((i, max([n for w, n in hits if w in held.index] or [0])))
    names = {k: max(set(v), key=v.count) for k, v in names.items()}
    print(f"MAESTRO: {len(rows) - len(unknown)} files mapped by their notes, {len(unknown)} not mapped")
    for i, held_hits in unknown:
        composer = cat.composer[i]
        first = composer.split(" / ")[0].split(" ")
        plain = f"{first[-1]},_{'_'.join(first[:-1])}" if len(first) > 1 else first[0]
        name = names.get(composer, plain)
        surnames = [p.split(" ")[-1] for p in composer.split(" / ")]
        rivals = held[held.composer.str.contains("|".join(map(re.escape, surnames)))]
        numbers = catalogue_numbers(cat.composition[i])
        same_number = any(numbers & catalogue_numbers(t) for t in rivals.composition)
        cat.loc[i, ["composer", "split"]] = [name, "train"]
        unsure = "Beethoven" in composer or same_number or held_hits >= c.SAME_MUSIC // 2
        if unsure:
            drop(cat, cat.index == i, "MAESTRO work not certain", show=False)
    set_ids(cat)


def choose_validation(cat):
    used = cat[(cat["drop"] == "") & (cat.split == "train") & (cat.source != "MAESTRO")]
    size = used.work.value_counts().sort_index()
    size = size[(size <= c.VAL_MAX_PERFORMANCES) & ~size.index.str.contains("|".join(c.FAMOUS))]
    beethoven = size[size.index.str.startswith(c.BEETHOVEN)]
    sonatas = beethoven[beethoven.index.str.contains("Piano_Sonata_No")]
    pieces = beethoven.drop(sonatas.index)
    pieces = pieces[pieces >= 10]
    others = size.drop(beethoven.index)
    count = round(c.VAL_SHARE * used.work.nunique())
    chosen = [
        *sonatas.sample(min(c.VAL_SONATAS, len(sonatas)), random_state=c.SEED).index,
        *pieces.sample(min(c.VAL_OTHER_BEETHOVEN, len(pieces)), random_state=c.SEED).index,
    ]
    chosen += list(others.sample(max(count - len(chosen), 1), random_state=c.SEED).index)
    cat.loc[cat.work.isin(chosen), "split"] = "val"
    print(f"validation: {len(chosen)} works")


def shared_music(cat, out):
    """All (row, other work) pairs that share music, for the rows in use."""
    rows = cat[cat["drop"] == ""]
    pairs = [
        (i, w, n)
        for i, (_, hits) in zip(rows.index, match(rows, out), strict=True)
        for w, n in hits
        if n >= c.SAME_MUSIC
    ]
    return pd.DataFrame(pairs, columns=["row", "other", "shared"])


def remove_leaks(cat, out, rounds=8):
    """Make sure that no music is in two splits. Return a log of what was found.

    For works A and B in different splits, count the performances of each that hold music of the other.
    Most of both: it is one work with two names, so the work that is less held out moves.
    Else: the side with fewer such files holds the odd ones (encores, wrong labels). Drop those.
    """
    rank = {"train": 0, "val": 1, "test": 2}
    drop(cat, cat.work.isin(c.EXCLUDED_WORKS), "excluded by hand: see config.py")
    log = []
    for n in range(1, rounds + 1):
        used = cat[cat["drop"] == ""]
        build_index(used, out)
        pairs = shared_music(cat, out)
        info = used.drop_duplicates("work_id").set_index("work_id")
        size = used.work_id.value_counts()
        pairs["mine"] = cat.work_id[pairs.row].to_numpy()
        if n == 1:  # labels that the notes contradict
            own = pairs[pairs.mine == pairs.other].row
            foreign = pairs[pairs.mine != pairs.other].row
            wrong = cat.index.isin(foreign) & ~cat.index.isin(own)
            drop(cat, wrong, "wrong label: the notes match another work only")
            continue  # the index held these files too, so build it again
        across = info.split[pairs.mine].to_numpy() != info.split[pairs.other].to_numpy()
        pairs = pairs[across]
        if pairs.empty:
            print(f"leak round {n}: nothing left")
            break
        rows_of = {k: g.row.tolist() for k, g in pairs.groupby(["mine", "other"])}
        moves = {}
        for a, b in {tuple(sorted(k)) for k in rows_of}:
            in_a, in_b = rows_of.get((a, b), []), rows_of.get((b, a), [])
            share_a, share_b = len(in_a) / size[a], len(in_b) / size[b]
            low, high = sorted([a, b], key=lambda w: rank[info.split[w]])
            entry = {
                "round": n,
                "work": info.work[low],
                "split": info.split[low],
                "held_out_work": info.work[high],
                "held_out_split": info.split[high],
                "work_files": f"{len(rows_of.get((low, high), []))}/{size[low]}",
                "held_out_files": f"{len(rows_of.get((high, low), []))}/{size[high]}",
            }
            if min(share_a, share_b) > 0.5:
                target = info.split[high]
                if rank[target] > rank.get(moves.get(low), -1):
                    moves[low] = target
                entry["action"] = f"same work: moved to {target}"
            else:
                a_is_odd = not in_b or (in_a and len(in_a) <= len(in_b))
                odd = in_a if a_is_odd else in_b
                side = a if a_is_odd else b
                drop(cat, cat.index.isin(odd), "leak: holds music of a work in another split", show=False)
                entry["action"] = f"dropped {len(odd)} files of the {info.split[side]} side"
            log.append(entry)
        for w, target in moves.items():
            cat.loc[cat.work_id == w, "split"] = target
        print(f"leak round {n}: {len(log)} pairs in the log, {len(moves)} works moved", flush=True)
    else:
        print("WARNING: leaks remain after the last round")
    return pd.DataFrame(log)


def drop_odd_held_out(cat, out):
    """Second pass, file by file: find single held-out files with music that train has.

    remove_leaks trusts a fingerprint only if two files of a work have it, so it can miss one file with
    a wrong label. Here every held-out file counts as its own work. Fingerprints of the real work are in
    many files, so MAX_WORKS removes them. What is left shows what is odd in each file.
    """
    used = cat[cat["drop"] == ""]
    held = used[used.split != "train"]
    build_index(held.assign(work_id=held.index), out, per_movement=10**6)
    odd = set()
    for i, (_, hits) in zip(used.index, match(used, out), strict=True):
        odd |= {f for f, n in hits if n >= c.SAME_MUSIC and used.split[f] != used.split[i]}
    drop(cat, cat.index.isin(odd), "leak: odd held-out file with music of another split")


def audit(cat, out):
    """Second leak check, stricter: index only the held-out files, up to 40 per movement, and trust
    a fingerprint even if one file alone has it. List every train file that still shares music."""
    used = cat[cat["drop"] == ""]
    build_index(used[used.split != "train"], out, per_movement=40, min_support=1)
    train = used[used.split == "train"]
    info = used.drop_duplicates("work_id").set_index("work_id")
    found = [
        (train.id[i], train.work[i], info.work[w], info.split[w], n, total)
        for i, (total, hits) in zip(train.index, match(train, out), strict=True)
        for w, n in hits
        if n >= c.SAME_MUSIC // 2
    ]
    cols = ["id", "work", "held_out_work", "held_out_split", "shared", "fingerprints"]
    return pd.DataFrame(found, columns=cols).sort_values("shared", ascending=False)


def make_splits(cat, out):
    cat["drop"] = ""
    set_ids(cat)
    check_quality(cat)
    drop_duplicates(cat, out)
    map_maestro(cat, out)
    choose_validation(cat)
    log = remove_leaks(cat, out)
    drop_odd_held_out(cat, out)
    log.to_csv(out / "leaks.csv", index=False)
    rest = audit(cat, out)
    drop(cat, cat.id.isin(rest.id[rest.shared >= c.SAME_MUSIC]), "leak: strict audit")
    rest[rest.shared < c.SAME_MUSIC].to_csv(out / "audit.csv", index=False)
    return cat
