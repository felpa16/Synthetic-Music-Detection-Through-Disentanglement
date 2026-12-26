#!/usr/bin/env python3
"""Same-album style pairs from MusicBrainz's bulk dump, without the web API.

Replaces the lookups of mine_artist_pairs.py, which depend on a rate-limited
server (one song per request; ~7 days when it is busy). MusicBrainz publishes a
"canonical data" dump: one CSV with artist, release and title of its recordings
(2.4 GB compressed, 7.7 GB of text). It is streamed once and never stored; only
the rows matching a downloaded song are kept.

A song matches a row when the title is the same (without parentheses, case or
accents) and the artist credit is the performer:
  * the same name, or the same up to the first accompaniment word;
  * or one contains the other as whole words, if the shorter has two or more
    words ("Prince" must not match "Prince Royce").

Two songs of one performer are a same_album pair when they share a release
title. Titles, not release ids: the dump may place two songs of one album on
different editions. Releases that look like compilations or live albums are
skipped, by name, as are self-titled ones, since the dump does not give the release type. The dump has
no dates, so there are no within_year pairs.

Same-album pairs already found by mine_artist_pairs.py are added, and its
lookups are used to check this method. Output has the same format, so
build_style_manifest.py reads it unchanged. Needs curl, zstd and tar.

Example:
    python3 scripts/mine_album_pairs.py
"""

from __future__ import annotations

import argparse
import collections
import csv
import io
import itertools
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

from mine_artist_pairs import (  # noqa: E402
    DEFAULT_USER_AGENT,
    StylePair,
    build_pairs,
    eligible_performers,
    fold,
    primary_name,
    query_name,
    read_cache,
    title_key,
)
from shs100k_meta import DEFAULT_DATA_ROOT, Track  # noqa: E402

DUMPS = "https://data.metabrainz.org/pub/musicbrainz/canonical_data/"
NOT_AN_ALBUM = re.compile(
    r"\b(greatest|hits?|best|collections?|anthology|essentials?|"
    # the same words in the languages SHS100K covers most (accents are folded)
    r"antologia|anthologie|melhor(es)?|mejor(es)?|meglio|exitos|sucessos|successi|"
    r"succes|coleccion|colecao|collezione|coletanea|kollektion|ao vivo|en vivo|"
    r"dal vivo|en directo|en concierto|relicario|introduction|"
    r"lost album|last lost|artifacts|hours of darkness|outtakes|"
    r"compilation|retrospective|complete|box set|boxset|singles|gold|platinum|"
    r"icon|legends?|masters|ultimate|definitive|selection|sampler|favou?rites|"
    r"live|concert|unplugged|bbc|sessions?|demos?|remix(es|ed)?|bootleg|"
    r"karaoke|tribute|\d+ (songs|tracks|classics|originals?)|"
    r"(19|20)\d\d (19|20)?\d\d)\b"
)


def latest_dump_url() -> str:
    request = urllib.request.Request(DUMPS, headers={"User-Agent": DEFAULT_USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        names = re.findall(r"musicbrainz-canonical-dump-[\d-]+", response.read().decode())
    if not names:
        raise SystemExit(f"no canonical dump listed at {DUMPS}")
    name = max(names)
    return f"{DUMPS}{name}/{name}.tar.zst"


class ArtistIndex:
    """Artist credit -> the performers it may be."""

    def __init__(self, performers: dict[str, list[Track]]) -> None:
        self.exact: dict[str, set[str]] = collections.defaultdict(set)
        self.parts: dict[str, set[str]] = collections.defaultdict(set)
        for performer, tracks in performers.items():
            for name in {fold(query_name(tracks[0].artist)), fold(tracks[0].artist)}:
                if not name:
                    continue
                self.exact[name].add(performer)
                for part in self.word_runs(name):
                    self.parts[part].add(performer)

    @staticmethod
    def word_runs(name: str) -> set[str]:
        """Runs of two or more whole words; long credits are truncated."""
        words = name.split()[:12]
        return {
            " ".join(words[i:j])
            for i in range(len(words))
            for j in range(i + 2, len(words) + 1)
        }

    def match(self, credit: str) -> set[str]:
        found: set[str] = set()
        for name in {fold(credit), fold(primary_name(credit))}:
            if not name:
                continue
            found |= self.exact.get(name, set())
            if " " in name:
                found |= self.parts.get(name, set())  # the performer contains it
                for part in self.word_runs(name):  # it contains the performer
                    found |= self.exact.get(part, set())
        return found


def scan_dump(url: str, performers: dict[str, list[Track]]) -> dict[str, set[str]]:
    """Track key -> titles of the releases its song appears on."""
    index = ArtistIndex(performers)
    songs: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
    for performer, tracks in performers.items():
        for track in tracks:
            title = title_key(track.title)
            if title:
                songs[performer, title].append(track.key)

    releases: dict[str, set[str]] = collections.defaultdict(set)
    command = (
        'set -o pipefail; curl -sSf --retry 3 "$0" | zstd -dcq '
        "| tar -xOf - --include '*/canonical_musicbrainz_data.csv'"
        if sys.platform == "darwin"
        else 'set -o pipefail; curl -sSf --retry 3 "$0" | zstd -dcq '
        "| tar -xOf - --wildcards '*/canonical_musicbrainz_data.csv'"
    )
    process = subprocess.Popen(
        ["bash", "-c", command, url], stdout=subprocess.PIPE, bufsize=1 << 20
    )
    reader = csv.reader(
        io.TextIOWrapper(process.stdout, encoding="utf-8", errors="replace", newline="")
    )
    column = {name: i for i, name in enumerate(next(reader))}
    credit_id, credit_name = column["artist_credit_id"], column["artist_credit_name"]
    release_name, song_name = column["release_name"], column["recording_name"]
    started = time.monotonic()
    current, matched = None, set()
    n = 0
    for n, row in enumerate(reader, start=1):
        if row[credit_id] != current:  # rows come grouped by artist credit
            current = row[credit_id]
            matched = index.match(row[credit_name])
        if matched:
            title = title_key(row[song_name])
            for performer in matched:
                for key in songs.get((performer, title), ()):
                    releases[key].add(row[release_name])
        if n % 5_000_000 == 0:
            print(f"  {n / 1e6:.0f}M rows, {len(releases)} songs found, "
                  f"{time.monotonic() - started:.0f} s")
    if process.wait() != 0:
        raise SystemExit("the download or decompression failed; nothing was written")
    print(f"  {n / 1e6:.1f}M rows in {time.monotonic() - started:.0f} s")
    return releases


def album_titles(releases: list[str] | set[str], performer: str) -> dict[str, str]:
    """Normalized title -> title, for releases that look like studio albums.

    Self-titled releases are skipped: an artist often has several, from
    different years, and a title alone cannot tell them apart.
    """
    albums = {}
    for release in sorted(releases):
        if NOT_AN_ALBUM.search(fold(release)):
            continue
        key = title_key(release)
        if key and key != title_key(performer):
            albums.setdefault(key, release)
    return albums


def pairs_from_releases(
    performers: dict[str, list[Track]], releases: dict[str, list[str]]
) -> list[StylePair]:
    pairs = []
    for performer, tracks in sorted(performers.items()):
        albums = {t.key: album_titles(releases[t.key], performer) for t in tracks if t.key in releases}
        known = [t for t in tracks if albums.get(t.key)]
        for a, b in itertools.combinations(known, 2):
            if a.song_id == b.song_id or a.youtube_id == b.youtube_id:
                continue
            shared = sorted(albums[a.key].keys() & albums[b.key].keys())
            if shared:
                title = albums[a.key][shared[0]]
                pairs.append(StylePair(performer, "same_album", a, b, None,
                                       title, title, None, None))
    return pairs


def compare_with_lookups(
    performers: dict[str, list[Track]],
    releases: dict[str, list[str]],
    cache: dict[str, dict],
    dump_pairs: list[StylePair],
    api_pairs: list[StylePair],
) -> None:
    looked_up = {t.key for tracks in performers.values() for t in tracks} & cache.keys()
    if not looked_up:
        return
    ok = {k for k in looked_up if cache[k]["status"] == "ok"}
    found = looked_up & releases.keys()
    print(f"\ncheck against {len(looked_up)} earlier lookups:")
    print(f"  song found: API {len(ok)}, dump {len(found)}, both {len(ok & found)}")
    with_album = {k for k in ok if cache[k].get("album")}
    api = {(p.a.key, p.b.key) for p in api_pairs}
    dump = {(p.a.key, p.b.key) for p in dump_pairs
            if p.a.key in with_album and p.b.key in with_album}
    print(f"  same-album pairs where the API knew both albums: API {len(api)}, "
          f"dump {len(dump)}, both {len(api & dump)}")
    for a, b in sorted(dump - api)[:8]:
        print(f"    dump only: {cache[a]['query_artist']}: {cache[a]['query_title']} "
              f"[{cache[a]['album']['title']}] / {cache[b]['query_title']} "
              f"[{cache[b]['album']['title']}]")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--split", default="train", choices=("train", "val", "test"))
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT,
                        help="where logs/{split}_downloaded_songs.csv lives")
    parser.add_argument("--out", type=Path, default=DEFAULT_DATA_ROOT / "artist_pairs")
    parser.add_argument("--dump-url", default=None, help="default: the latest dump")
    parser.add_argument("--rescan", action="store_true",
                        help="stream the dump again even if its matches are saved")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)

    performers = eligible_performers(args.split, args.data_root, "exact", False)
    n_tracks = sum(map(len, performers.values()))
    print(f"{len(performers)} performers with >= 2 downloaded works, {n_tracks} recordings")

    args.out.mkdir(parents=True, exist_ok=True)
    matches_path = args.out / f"dump_matches_{args.split}.json"
    if matches_path.exists() and not args.rescan:
        print(f"using the matches saved in {matches_path}")
    else:
        url = args.dump_url or latest_dump_url()
        print(f"streaming {url}")
        found = scan_dump(url, performers)
        with open(matches_path, "w", encoding="utf-8") as f:
            json.dump({"url": url, "releases": {k: sorted(v) for k, v in found.items()}},
                      f, ensure_ascii=False)
    with open(matches_path, encoding="utf-8") as f:
        releases = json.load(f)["releases"]

    dump_pairs = pairs_from_releases(performers, releases)
    cache = read_cache(args.out / f"musicbrainz_{args.split}.jsonl")
    api_pairs = [p for p in build_pairs(performers, cache, 365, True)
                 if p.relation == "same_album"]
    compare_with_lookups(performers, releases, cache, dump_pairs, api_pairs)

    merged = {(p.a.key, p.b.key): p for p in [*dump_pairs, *api_pairs]}
    out = args.out / f"{args.split}.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for _, pair in sorted(merged.items()):
            f.write(json.dumps(pair.to_json(), ensure_ascii=False) + "\n")
    per_performer = collections.Counter(p.performer for p in merged.values())
    recordings = {t.key for p in merged.values() for t in (p.a, p.b)}
    print(f"\nsongs found      {len(releases)}/{n_tracks} ({len(releases) / n_tracks:.0%})")
    print(f"same-album pairs {len(merged)} over {len(per_performer)} performers and "
          f"{len(recordings)} recordings")
    print("largest          " + ", ".join(f"{n} ({c})" for n, c in per_performer.most_common(8)))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
