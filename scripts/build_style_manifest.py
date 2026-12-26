#!/usr/bin/env python3
"""Turn the mined same-artist pairs into style positives for a training manifest.

Reads the output of mine_artist_pairs.py and adds three files to an existing
manifest (experiments.md, sections 26 to 28):

    style_pairs.jsonl      pairs to train on
    style_val_pairs.jsonl  one pair for each of --val-performers performers whose
                           pairs are kept out of style_pairs.jsonl
    performers.json        performer id of every track of the manifest

Only pairs between two tracks of the manifest are used, so evaluation works
stay out. Performers are compared with the loose key of mine_artist_pairs.py:
it decides who may be a style *negative*, and there "Nat King Cole and His
Trio" must count as Nat King Cole.

The held-out performers are never style positives. Their recordings can still
appear in cover pairs and as negatives, in this run and in the earlier ones.

Example:
    python scripts/build_style_manifest.py --data-root $DATA \\
        --manifest train_w100_strict
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR.parent))

from mine_artist_pairs import performer_key  # noqa: E402
from shs100k_meta import DEFAULT_DATA_ROOT, split_tracks  # noqa: E402
from src.data.manifest import (  # noqa: E402
    StylePairEntry,
    manifest_dir,
    read_pairs,
    read_tracks,
    write_jsonl,
)

NOT_A_PERFORMER = {"", "various artists", "various", "unknown", "unknown artist",
                   "anonymous", "traditional"}


def performer_name(artist: str) -> str:
    # the loose key folds to ASCII, which empties names in other scripts
    return performer_key(artist, "loose") or performer_key(artist, "exact")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--manifest", default="train_w100_strict")
    parser.add_argument("--artist-pairs", type=Path,
                        default=DEFAULT_DATA_ROOT / "artist_pairs" / "train.jsonl",
                        help="output of mine_artist_pairs.py")
    parser.add_argument("--relations", nargs="+", default=["same_album"],
                        choices=("same_album", "within_year"))
    parser.add_argument("--val-performers", type=int, default=300)
    parser.add_argument("--min-duration", type=float, default=20.0,
                        help="seconds; must be at least the training window")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if not args.artist_pairs.exists():
        raise SystemExit(f"no {args.artist_pairs}; run scripts/mine_artist_pairs.py first")
    tracks = read_tracks(args.data_root, args.manifest)
    usable = {t.key for t in tracks if t.duration >= args.min_duration}
    sources = sorted({Path(t.audio).parts[1] for t in tracks})
    names = {t.key: performer_name(t.artist)
             for source in sources for t in split_tracks(source)}
    missing = [t.key for t in tracks if t.key not in names]
    if missing:
        raise SystemExit(f"{len(missing)} tracks have no SHS metadata, e.g. {missing[0]}")
    ids = {name: i for i, name in enumerate(sorted({names[t.key] for t in tracks}))}
    performers = {t.key: ids[names[t.key]] for t in tracks}

    dropped: Counter = Counter()
    by_performer: dict[int, list[StylePairEntry]] = defaultdict(list)
    with open(args.artist_pairs, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            a, b = row["key_a"], row["key_b"]
            if row["relation"] not in args.relations:
                dropped["other relation"] += 1
            elif a not in usable or b not in usable:
                dropped["track not in the manifest, or too short"] += 1
            elif performers[a] != performers[b] or names[a] in NOT_A_PERFORMER:
                dropped["not one identifiable performer"] += 1
            else:
                by_performer[performers[a]].append(
                    StylePairEntry(a, b, performers[a], row["relation"])
                )
    n_val = args.val_performers
    if len(by_performer) < 2 * n_val:
        raise SystemExit(
            f"only {len(by_performer)} performers have pairs; that is too few to hold "
            f"out {n_val}. Dropped: {dict(dropped)}"
        )

    rng = random.Random(args.seed)
    held_out = set(rng.sample(sorted(by_performer), n_val))
    val = [rng.choice(by_performer[p]) for p in sorted(held_out)]
    train = [pair for p in sorted(by_performer) if p not in held_out
             for pair in by_performer[p]]

    out = manifest_dir(args.data_root, args.manifest)
    write_jsonl(out / "style_pairs.jsonl", train)
    write_jsonl(out / "style_val_pairs.jsonl", val)
    with open(out / "performers.json", "w", encoding="utf-8") as f:
        json.dump(performers, f)

    recordings = {k for p in train for k in (p.key_a, p.key_b)}
    covers = read_pairs(args.data_root, args.manifest)
    linked = sum(p.key_a in recordings or p.key_b in recordings for p in covers)
    for reason, count in dropped.most_common():
        print(f"dropped {count:7d}  {reason}")
    print(f"style pairs     {len(train)} over {len(by_performer) - n_val} performers "
          f"and {len(recordings)} recordings")
    print(f"relations       {dict(Counter(p.relation for p in train))}")
    print(f"validation      {len(val)} pairs, one per held-out performer")
    print(f"linked covers   {linked}/{len(covers)} "
          f"({linked / max(len(covers), 1):.0%}) share a recording with a style pair")
    print(f"wrote {out}/style_pairs.jsonl, style_val_pairs.jsonl, performers.json")


if __name__ == "__main__":
    main()
