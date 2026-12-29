#!/usr/bin/env python3
"""The cover-factory grid: performers who each play the same works in one fixed style.

The style task of the disentanglement suite (experiments.md section 25, point
2a). Twelve prolific cover projects of SHS100K; the grid is every recording of
theirs of a work that at least --min-performers of them cover. The work then
says little about the performer, and the probe is split by work.

    # what is there, and the keys still to download (reads data/logs/*_downloaded_songs.csv)
    python scripts/factory_grid.py --missing factory_missing.txt
    python scripts/download_shs100k.py --split all --using-csv --keys factory_missing.txt

    # on the box: copy the grid's audio from S3 to $DATA/audio/{split}/
    python scripts/factory_grid.py --fetch $AUDIO_S3 --data-root $DATA
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR.parent))

from shs100k_meta import (  # noqa: E402
    DEFAULT_DATA_ROOT,
    SPLITS,
    Track,
    audio_dir,
    downloaded_csv,
    existing_audio,
    keys_from_csv,
    split_tracks,
)

FACTORIES = (
    "Twinkle Twinkle Little Rock Star",
    "Vitamin String Quartet",
    "Midnite String Quartet",
    "8 Bit Arcade",
    "Roma Symphony Orchestra",
    "Yoga Pop Ups",
    "3 na Bossa",
    "Fausto Papetti",
    "8-Bit Misfits",
    "Acoustic Heartstrings",
    "Lullaby Baby Trio",
    "Music Box Mania",
)


def grid_tracks(min_performers: int = 3) -> dict[str, tuple[str, Track]]:
    """Track key -> (split, track), for works listed under >= min_performers factories."""
    listed = {
        t.key: (split, t)
        for split in SPLITS
        for t in split_tracks(split)
        if t.artist in FACTORIES
    }
    performers: dict[int, set[str]] = defaultdict(set)
    for _, track in listed.values():
        performers[track.song_id].add(track.artist)
    return {
        key: (split, track)
        for key, (split, track) in listed.items()
        if len(performers[track.song_id]) >= min_performers
    }


def fetch(grid: dict[str, tuple[str, Track]], audio_s3: str, data_root: Path) -> None:
    from src.s3 import S3

    bucket, _, prefix = audio_s3.removeprefix("s3://").strip("/").partition("/")
    s3 = S3(bucket)
    jobs = []
    for split in SPLITS:
        wanted = {key for key, (s, _) in grid.items() if s == split}
        wanted -= set(existing_audio(data_root, split))
        out_dir = audio_dir(data_root, split)
        out_dir.mkdir(parents=True, exist_ok=True)
        base = f"{prefix}/{split}/" if prefix else f"{split}/"
        for s3_key in s3.list_keys(base):
            name = Path(s3_key).name
            if Path(name).stem in wanted and not name.endswith(".part"):
                jobs.append((s3_key, out_dir / name))
    print(f"fetching {len(jobs)} files")

    def get(job: tuple[str, Path]) -> None:
        s3_key, path = job
        part = path.with_name(path.name + ".part")  # existing_audio ignores .part
        s3.get_file(s3_key, part)
        part.replace(path)

    with ThreadPoolExecutor(16) as pool:
        list(pool.map(get, jobs))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--min-performers", type=int, default=3)
    parser.add_argument("--missing", type=Path, help="write the keys not downloaded yet here")
    parser.add_argument("--fetch", metavar="s3://BUCKET/PREFIX",
                        help="copy the grid's audio from PREFIX/{split}/ to the data root")
    args = parser.parse_args()

    grid = grid_tracks(args.min_performers)
    if args.fetch:
        fetch(grid, args.fetch, args.data_root)
    have: set[str] = set()
    for split in SPLITS:
        have |= set(existing_audio(args.data_root, split))
        if not args.fetch:  # on the box only files on disk count
            have |= keys_from_csv(downloaded_csv(args.data_root, split))

    listed = Counter(track.artist for _, track in grid.values())
    present = Counter(track.artist for key, (_, track) in grid.items() if key in have)
    for artist in FACTORIES:
        print(f"  {artist:34s} {present[artist]:4d} of {listed[artist]:4d}")
    works = {track.song_id for _, track in grid.values()}
    print(f"grid: {len(grid)} recordings of {len(works)} works, {sum(present.values())} present")
    if args.missing:
        missing = sorted(set(grid) - have)
        args.missing.write_text("".join(f"{key}\n" for key in missing), encoding="utf-8")
        print(f"wrote {len(missing)} missing keys to {args.missing}")


if __name__ == "__main__":
    main()
