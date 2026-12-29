#!/usr/bin/env python3
"""The recordings of the song-classification probe (experiments.md section 35).

The --songs works of val50 and test50 (no encoder was trained on them) with the
most different performers downloaded, and equally many recordings of each: as
many as the last of them has performers, one per performer. Performers who play
several of the chosen songs are taken first, because they separate song from
style; the rest are drawn at random.

The selection is written once, to splits/song_probe.csv, so that every machine
uses the same recordings:

    python scripts/song_set.py --write                                  # Mac: needs data/logs/
    python scripts/song_set.py --fetch $AUDIO_S3 --data-root $DATA      # box
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR.parent))

from factory_grid import fetch  # noqa: E402
from shs100k_meta import (  # noqa: E402
    DEFAULT_DATA_ROOT,
    Track,
    designated_splits,
    downloaded_csv,
    existing_audio,
    keys_from_csv,
    split_tracks,
)

SELECTION = SCRIPTS_DIR.parent / "splits" / "song_probe.csv"
FIELDS = ("key", "source", "set", "work", "song", "performer")


def performer_id(artist: str) -> str:
    return " ".join(artist.lower().split())


def read_selection() -> list[dict]:
    with open(SELECTION, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def select(data_root: Path, n_songs: int, seed: int) -> list[dict]:
    set_of = {work: (name, source) for name, works in designated_splits().items()
              for work, source in works.items()}
    played: dict[int, dict[str, Track]] = defaultdict(dict)  # work -> performer -> track
    titles: dict[int, Counter] = defaultdict(Counter)
    for source in ("val", "test"):
        have = keys_from_csv(downloaded_csv(data_root, source)) | set(
            existing_audio(data_root, source))
        for track in sorted(split_tracks(source), key=lambda t: t.key):
            if track.key in have and set_of.get(track.song_id, ("", ""))[1] == source:
                played[track.song_id].setdefault(performer_id(track.artist), track)
                titles[track.song_id][track.title] += 1
    songs = sorted(played, key=lambda work: (-len(played[work]), work))[:n_songs]
    per_song = min(len(played[work]) for work in songs)
    n_played = Counter(p for work in songs for p in played[work])
    rng = random.Random(seed)
    rows = []
    for work in songs:
        performers = sorted(played[work])
        rng.shuffle(performers)
        performers.sort(key=lambda p: -n_played[p])  # stable: ties stay shuffled
        name, source = set_of[work]
        rows += [
            {"key": played[work][p].key, "source": source, "set": name, "work": work,
             "song": titles[work].most_common(1)[0][0], "performer": p}
            for p in sorted(performers[:per_song])
        ]
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--write", action="store_true", help=f"write {SELECTION.name}")
    parser.add_argument("--songs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fetch", metavar="s3://BUCKET/PREFIX",
                        help="copy the selected audio from PREFIX/{split}/ to the data root")
    args = parser.parse_args()

    if args.write:
        rows = select(args.data_root, args.songs, args.seed)
        with open(SELECTION, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {SELECTION}")
    rows = read_selection()
    if args.fetch:
        fetch({r["key"]: (r["source"], None) for r in rows}, args.fetch, args.data_root)
    on_disk = {s: set(existing_audio(args.data_root, s)) for s in ("val", "test")}
    present = Counter(r["song"] for r in rows if r["key"] in on_disk[r["source"]])
    for (song, name), n in Counter((r["song"], r["set"]) for r in rows).items():
        print(f"  {song:36s} {name:7s} {n:4d} recordings, {present[song]:4d} on disk")
    songs_of = Counter(r["performer"] for r in rows)
    crossed = sum(n for n in songs_of.values() if n > 1)
    print(f"{len(rows)} recordings by {len(songs_of)} performers; {crossed} of them by "
          "performers with 2 or more of the songs")


if __name__ == "__main__":
    main()
