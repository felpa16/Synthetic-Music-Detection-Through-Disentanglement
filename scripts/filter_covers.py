#!/usr/bin/env python3
"""Stricter cover positives: keep only the windows that really match.

align_covers.py accepts a pair on one score for the whole track, and training
then centres a window on any point of the path that fits inside both tracks.
Listening showed that many such windows do not share content (experiments.md,
section 22). This script judges every *anchor* (path point) by the two
S-second windows centred on it, and drops the anchors, and the pairs, that fail.

Per anchor:

  coverage     share of the beats inside each window that the path matches one
               to one with a beat inside the other window; the worse side counts.
               Rejects windows running past the aligned stretch, paths full of
               gaps, and large tempo differences.
  chroma corr  correlation of the matched beats' chroma, B transposed by the
               OTI, after subtracting each track's own mean chroma. Without the
               subtraction, two unrelated songs in one key already look alike.

Per pair:

  * whole-track score >= --min-score, as before;
  * different performers and different videos (--allow-same-performer to skip):
    a content positive should change the style;
  * not a near-duplicate recording (same key, same tempo, near-identical chroma);
  * at least --min-anchors anchors pass.

Per work, at most --kept-per-song pairs, spreading them over as many recordings
as possible and preferring higher correlation among equally fresh ones. Works
with few good pairs stay below K; nothing fills them up.

The correlation threshold is calibrated without labels. Pairs of tracks from
*different* works go through the same alignment and the same filter; the share
that survives is the null rate. The estimated false share is

    null rate x candidate pairs / accepted pairs

which treats every candidate as a non-cover, so for that kind of error it is an
upper bound. By default the lowest threshold with an estimated false share
<= --target-false is used; --min-corr sets it by hand. The null does NOT cover
two different sections of the same song (verse against chorus), nor covers with
the same chords and another melody: chroma is harmony. Check those by ear.

Reads   manifests/{manifest}/tracks.jsonl, chroma/{source}/, alignments/{source}/
Writes  manifests/{out}/{tracks,pairs}.jsonl and filter.json
        alignments_strict/{out}/*.npz, holding ONLY the accepted anchors

Because the new alignment files hold only accepted anchors, train.py,
extract_mert_features.py and listen_pairs.py work on the new manifest unchanged.
Every alignment on disk is a candidate, not only the previous K selection.
CPU only; no audio is read.

Examples:
    python scripts/filter_covers.py --data-root $DATA --dry-run --workers 8
    python scripts/filter_covers.py --data-root $DATA --workers 8
    python scripts/listen_pairs.py --data-root $DATA --split train_w100_strict \\
        --n 30 --audio-s3 $AUDIO_S3 --out listen_strict
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR.parent))

from align_covers import (  # noqa: E402
    _numba_private_cache,
    optimal_transposition_index,
    smith_waterman_path,
)
from mine_artist_pairs import performer_key  # noqa: E402
from shs100k_meta import (  # noqa: E402
    DEFAULT_DATA_ROOT,
    Track,
    alignment_dir,
    chroma_dir,
    split_tracks,
)
from src.data.manifest import (  # noqa: E402
    PairEntry,
    TrackEntry,
    manifest_dir,
    read_tracks,
    write_jsonl,
)

CORR_GRID = np.round(np.arange(0.20, 0.951, 0.05), 2)
COVERAGE_GRID = (0.5, 0.6, 0.7, 0.8, 0.9)


@dataclass(frozen=True)
class Job:
    """One pair to score. alignment=None: align it here (a null pair)."""

    key_a: str
    key_b: str
    chroma_a: str
    chroma_b: str
    alignment: str | None
    duration_a: float
    duration_b: float
    half_window: float
    min_score: float
    match_quantile: float
    gap: float


@dataclass
class Scored:
    """A pair's in-bounds anchors, or the reason it has none."""

    job: Job
    status: str  # "ok" or why the pair is out
    score: float = 0.0
    oti: int = 0
    slope: float = 0.0  # B seconds per A second along the path
    path_corr: float = 0.0  # chroma correlation over the whole path
    t_a: np.ndarray | None = None
    t_b: np.ndarray | None = None
    coverage: np.ndarray | None = None
    corr: np.ndarray | None = None

    def accepted(self, min_corr: float, min_coverage: float) -> np.ndarray:
        return (self.corr >= min_corr) & (self.coverage >= min_coverage)


# --------------------------------------------------------------------------
# Scoring one pair
# --------------------------------------------------------------------------


def _beat_indices(times: np.ndarray, path_times: np.ndarray) -> np.ndarray:
    """Beat index of each path time; the path stores the beat times verbatim."""
    index = np.clip(np.searchsorted(times, path_times), 0, len(times) - 1)
    if not np.array_equal(times[index], path_times):
        raise ValueError("alignment does not match the chroma on disk")
    return index


def anchor_statistics(
    chroma_a: np.ndarray,  # (12, T_a)
    times_a: np.ndarray,
    chroma_b: np.ndarray,  # (12, T_b), already transposed to A's key
    times_b: np.ndarray,
    index_a: np.ndarray,  # (L,) beat indices along the path
    index_b: np.ndarray,
    half: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """(coverage (L,), chroma correlation (L,), correlation over the path)."""
    t_a, t_b = times_a[index_a], times_b[index_b]
    # A diagonal step matches a new beat of A to a new beat of B. Gap steps
    # advance one side only and count as unmatched.
    matched = np.ones(len(index_a), dtype=bool)
    matched[1:] = (np.diff(index_a) == 1) & (np.diff(index_b) == 1)

    # Path points with both times inside the two windows. The path is monotone,
    # so they form one contiguous range [lo, hi) per anchor.
    lo = np.maximum(
        np.searchsorted(t_a, t_a - half, side="left"),
        np.searchsorted(t_b, t_b - half, side="left"),
    )
    hi = np.minimum(
        np.searchsorted(t_a, t_a + half, side="right"),
        np.searchsorted(t_b, t_b + half, side="right"),
    )

    def range_sum(values: np.ndarray) -> np.ndarray:
        total = np.concatenate(([0.0], np.cumsum(values, dtype=np.float64)))
        return total[hi] - total[lo]

    def beats_in_window(times: np.ndarray, centers: np.ndarray) -> np.ndarray:
        return np.searchsorted(times, centers + half, side="right") - np.searchsorted(
            times, centers - half, side="left"
        )

    n_matched = range_sum(matched)
    coverage = np.minimum(
        n_matched / np.maximum(beats_in_window(times_a, t_a), 1),
        n_matched / np.maximum(beats_in_window(times_b, t_b), 1),
    )

    a = (chroma_a - chroma_a.mean(axis=1, keepdims=True))[:, index_a]
    b = (chroma_b - chroma_b.mean(axis=1, keepdims=True))[:, index_b]
    dot = (a * b).sum(axis=0) * matched
    energy_a = (a * a).sum(axis=0) * matched
    energy_b = (b * b).sum(axis=0) * matched
    corr = range_sum(dot) / np.sqrt(
        np.maximum(range_sum(energy_a) * range_sum(energy_b), 1e-12)
    )
    path_corr = float(
        dot.sum() / np.sqrt(max(float(energy_a.sum() * energy_b.sum()), 1e-12))
    )
    return coverage, corr, path_corr


def score_pair(job: Job) -> Scored:
    try:
        if job.alignment is not None:
            with np.load(job.alignment) as data:
                score, oti = float(data["score"]), int(data["oti"])
                path_a, path_b = data["t_a"], data["t_b"]
            if score < job.min_score:
                return Scored(job, "whole-track score")
        with np.load(job.chroma_a) as data:
            chroma_a, times_a = data["chroma"], data["times"]
        with np.load(job.chroma_b) as data:
            chroma_b, times_b = data["chroma"], data["times"]

        if job.alignment is not None:
            chroma_b = np.roll(chroma_b, oti, axis=0)
            index_a = _beat_indices(times_a, path_a)
            index_b = _beat_indices(times_b, path_b)
        else:  # exactly align_covers.align_worker, without writing a file
            oti = optimal_transposition_index(chroma_a, chroma_b)
            chroma_b = np.roll(chroma_b, oti, axis=0)
            path, score = smith_waterman_path(
                chroma_a.T @ chroma_b, job.match_quantile, job.gap
            )
            if len(path) == 0 or score < job.min_score:
                return Scored(job, "whole-track score")
            index_a, index_b = path[:, 0], path[:, 1]

        coverage, corr, path_corr = anchor_statistics(
            chroma_a, times_a, chroma_b, times_b, index_a, index_b, job.half_window
        )
        t_a, t_b = times_a[index_a], times_b[index_b]
        half = job.half_window
        fits = (
            (t_a >= half)
            & (t_a <= job.duration_a - half)
            & (t_b >= half)
            & (t_b <= job.duration_b - half)
        )
        if not fits.any():
            return Scored(job, "no window fits both tracks")
        span_a = max(float(t_a[-1] - t_a[0]), 1e-6)
        return Scored(
            job, "ok", score, oti, float(t_b[-1] - t_b[0]) / span_a, path_corr,
            t_a[fits], t_b[fits],
            coverage[fits].astype(np.float32), corr[fits].astype(np.float32),
        )
    except Exception as exc:
        return Scored(job, f"error: {type(exc).__name__}: {exc}")


def score_all(jobs: list[Job], workers: int, label: str) -> list[Scored]:
    results: list[Scored] = []
    started = time.time()
    with ProcessPoolExecutor(workers, initializer=_numba_private_cache) as pool:
        for i, result in enumerate(pool.map(score_pair, jobs, chunksize=32), 1):
            results.append(result)
            if i % 5000 == 0 or i == len(jobs):
                rate = i / max(time.time() - started, 1e-9)
                print(f"[{label}] {i}/{len(jobs)} ({rate:.0f} pairs/s)")
    errors = [r for r in results if r.status.startswith("error")]
    if errors:
        print(f"[{label}] {len(errors)} pairs failed; first: "
              f"{errors[0].job.key_a} / {errors[0].job.key_b}: {errors[0].status}")
    return results


# --------------------------------------------------------------------------
# Which pairs to score
# --------------------------------------------------------------------------


def source_split(track: TrackEntry) -> str:
    """Official split a track's files live under: audio/{source}/{file}."""
    return Path(track.audio).parts[1]


def same_performer(a: Track, b: Track) -> bool:
    exact_a, exact_b = performer_key(a.artist, "exact"), performer_key(b.artist, "exact")
    if exact_a == exact_b:
        return True
    # "loose" folds to ASCII, which empties names in other scripts
    loose_a, loose_b = performer_key(a.artist, "loose"), performer_key(b.artist, "loose")
    return bool(loose_a) and loose_a == loose_b


def real_jobs(
    data_root: Path,
    tracks: dict[str, TrackEntry],
    meta: dict[str, Track],
    allow_same_performer: bool,
    make_job,
) -> tuple[list[Job], Counter]:
    """Every alignment on disk between two usable tracks of the manifest."""
    dropped: Counter = Counter()
    jobs: list[Job] = []
    for source in sorted({source_split(t) for t in tracks.values()}):
        directory = alignment_dir(data_root, source)
        paths = sorted(directory.glob("*.npz"))
        print(f"[{source}] {len(paths)} alignment files in {directory}")
        for path in paths:
            song, ver_a, ver_b = path.stem.split("_")
            key_a, key_b = f"{song}_{ver_a}", f"{song}_{ver_b}"
            if key_a not in tracks or key_b not in tracks:
                dropped["track not in the manifest, or no chroma"] += 1
                continue
            a, b = meta.get(key_a), meta.get(key_b)
            if a and b and a.youtube_id == b.youtube_id:
                dropped["same video"] += 1
                continue
            if a and b and not allow_same_performer and same_performer(a, b):
                dropped["same performer"] += 1
                continue
            jobs.append(make_job(key_a, key_b, str(path)))
    return jobs, dropped


def null_jobs(tracks: dict[str, TrackEntry], n: int, seed: int, make_job) -> list[Job]:
    """n pairs of tracks from different works of the same source split.

    Works are drawn uniformly and then a track within each, so the largest
    cliques do not dominate the null.
    """
    by_source: dict[str, dict[int, list[str]]] = defaultdict(lambda: defaultdict(list))
    for track in tracks.values():
        by_source[source_split(track)][track.song_id].append(track.key)
    sources = sorted(s for s, works in by_source.items() if len(works) >= 2)
    if not sources:
        raise SystemExit("the null needs at least two works with chroma")
    weights = [sum(map(len, by_source[s].values())) for s in sources]
    rng = random.Random(seed)
    jobs = []
    for _ in range(n):
        works = by_source[rng.choices(sources, weights)[0]]
        work_a, work_b = rng.sample(sorted(works), 2)
        jobs.append(make_job(rng.choice(works[work_a]), rng.choice(works[work_b]), None))
    return jobs


# --------------------------------------------------------------------------
# Thresholds and selection
# --------------------------------------------------------------------------


def passing(
    results: list[Scored], min_corr: float, min_coverage: float, min_anchors: int
) -> list[Scored]:
    return [
        r for r in results
        if int(r.accepted(min_corr, min_coverage).sum()) >= min_anchors
    ]


def threshold_row(
    real: list[Scored],
    null: list[Scored],
    n_real: int,
    n_null: int,
    min_corr: float,
    min_coverage: float,
    min_anchors: int,
) -> dict:
    kept = passing(real, min_corr, min_coverage, min_anchors)
    n_false = len(passing(null, min_corr, min_coverage, min_anchors))
    null_rate = n_false / max(n_null, 1)
    return {
        "min_corr": float(min_corr),
        "min_coverage": float(min_coverage),
        "pairs": len(kept),
        "works": len({r.job.key_a.split("_")[0] for r in kept}),
        "null_passing": n_false,
        "null_rate": null_rate,
        "false_share": min(null_rate * n_real / len(kept), 1.0) if kept else None,
    }


def print_rows(rows: list[dict]) -> None:
    print("   corr  coverage    pairs  works  null pass     est. false")
    for r in rows:
        false = "-" if r["false_share"] is None else f"{r['false_share']:.1%}"
        print(f"   {r['min_corr']:.2f}      {r['min_coverage']:.2f} {r['pairs']:8d} "
              f"{r['works']:6d}  {r['null_passing']:5d} ({r['null_rate']:.2%})  {false:>8}")


def select_pairs(
    candidates: list[tuple[float, Scored]], kept_per_song: int
) -> list[Scored]:
    """Up to K pairs of one work: least-used recordings first, then best corr."""
    if kept_per_song <= 0 or len(candidates) <= kept_per_song:
        return [r for _, r in candidates]
    pool = sorted(candidates, key=lambda c: (-c[0], c[1].job.key_a, c[1].job.key_b))
    uses: Counter = Counter()
    chosen: list[Scored] = []
    while pool and len(chosen) < kept_per_song:
        # min() returns the first minimum, i.e. the highest correlation
        best = min(
            range(len(pool)),
            key=lambda i: uses[pool[i][1].job.key_a] + uses[pool[i][1].job.key_b],
        )
        _, result = pool.pop(best)
        uses[result.job.key_a] += 1
        uses[result.job.key_b] += 1
        chosen.append(result)
    return chosen


def write_pair(
    data_root: Path, relative_dir: Path, r: Scored, min_corr: float, min_coverage: float
) -> PairEntry:
    """Store the accepted anchors as an alignment file and describe the pair."""
    ok = r.accepted(min_corr, min_coverage)
    t_a, t_b = r.t_a[ok], r.t_b[ok]
    song, ver_a = r.job.key_a.split("_")
    relative = relative_dir / f"{song}_{ver_a}_{r.job.key_b.split('_')[1]}.npz"
    np.savez_compressed(
        data_root / relative,
        t_a=t_a, t_b=t_b, corr=r.corr[ok], coverage=r.coverage[ok],
        score=np.float32(r.score), oti=np.int32(r.oti),
    )
    return PairEntry(
        key_a=r.job.key_a, key_b=r.job.key_b, song_id=int(song),
        score=r.score, oti=r.oti, alignment=relative.as_posix(),
        t_a_first=float(t_a[0]), t_a_last=float(t_a[-1]),
        t_b_first=float(t_b[0]), t_b_last=float(t_b[-1]),
        n_points=int(len(t_a)),
    )


# --------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--manifest", default="train_w100", help="manifest to filter")
    parser.add_argument("--out", default=None, help="default: {manifest}_strict")
    parser.add_argument("--window-seconds", type=float, default=20.0)
    parser.add_argument("--min-score", type=float, default=0.2,
                        help="whole-track alignment score, as in align_covers.py")
    parser.add_argument("--min-coverage", type=float, default=0.8)
    parser.add_argument("--min-corr", type=float, default=None,
                        help="chroma correlation; default: calibrated on the null")
    parser.add_argument("--target-false", type=float, default=0.05,
                        help="estimated false share the calibration accepts")
    parser.add_argument("--min-anchors", type=int, default=8,
                        help="accepted anchors (beats) a pair needs")
    parser.add_argument("--duplicate-corr", type=float, default=0.97,
                        help="whole-path correlation above which a pair with the same "
                        "key and tempo counts as one recording (> 1 = off)")
    parser.add_argument("--allow-same-performer", action="store_true")
    parser.add_argument("--kept-per-song", type=int, default=40, help="0 = no cap")
    parser.add_argument("--null-pairs", type=int, default=5000)
    parser.add_argument("--match-quantile", type=float, default=0.8,
                        help="null alignment only; the value align_covers.py used")
    parser.add_argument("--gap", type=float, default=0.5,
                        help="null alignment only; the value align_covers.py used")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true",
                        help="print the tables and counts, write nothing")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    out_name = args.out or f"{args.manifest}_strict"
    if out_name == args.manifest:
        raise SystemExit("--out must differ from --manifest")

    all_tracks = read_tracks(args.data_root, args.manifest)
    sources = sorted({source_split(t) for t in all_tracks})
    chroma = {
        path.stem: path
        for source in sources
        for path in chroma_dir(args.data_root, source).glob("*.npz")
    }
    tracks = {
        t.key: t for t in all_tracks
        if t.key in chroma and t.duration >= args.window_seconds
    }
    print(f"[{args.manifest}] {len(all_tracks)} tracks, {len(tracks)} with chroma")
    if not tracks:
        raise SystemExit(f"no chroma under {args.data_root}/chroma; restore chroma.tgz")
    meta = {t.key: t for source in sources for t in split_tracks(source)}

    def make_job(key_a: str, key_b: str, alignment: str | None) -> Job:
        return Job(
            key_a, key_b, str(chroma[key_a]), str(chroma[key_b]), alignment,
            tracks[key_a].duration, tracks[key_b].duration, args.window_seconds / 2,
            args.min_score, args.match_quantile, args.gap,
        )

    jobs, dropped = real_jobs(
        args.data_root, tracks, meta, args.allow_same_performer, make_job
    )
    if not jobs:
        raise SystemExit(f"no candidate pairs; dropped: {dict(dropped)}")
    scored = score_all(jobs, args.workers, "covers")
    dropped.update(
        "error" if r.status.startswith("error") else r.status
        for r in scored if r.status != "ok"
    )
    real = []
    for r in scored:
        if r.status != "ok":
            continue
        if r.path_corr >= args.duplicate_corr and r.oti == 0 and abs(r.slope - 1) < 0.01:
            dropped["near-duplicate recording"] += 1
        else:
            real.append(r)

    null_scored = score_all(
        null_jobs(tracks, args.null_pairs, args.seed, make_job), args.workers, "null"
    )
    n_null = sum(not r.status.startswith("error") for r in null_scored)
    null = [r for r in null_scored if r.status == "ok"]

    print("\ndropped before the window test:")
    for reason, count in dropped.most_common():
        print(f"  {count:7d}  {reason}")
    print(f"  {len(real):7d}  pairs reach the window test")

    def row(corr: float, coverage: float) -> dict:
        return threshold_row(real, null, len(jobs), n_null, corr, coverage,
                             args.min_anchors)

    corr_rows = [row(c, args.min_coverage) for c in CORR_GRID]
    print(f"\ncorrelation threshold, at coverage {args.min_coverage} (before the K cap):")
    print_rows(corr_rows)

    min_corr = args.min_corr
    if min_corr is None:
        good = [r for r in corr_rows
                if r["false_share"] is not None and r["false_share"] <= args.target_false]
        if not good:
            raise SystemExit(
                f"no threshold reaches an estimated false share of {args.target_false:.0%}; "
                f"choose one from the table with --min-corr"
            )
        min_corr = good[0]["min_corr"]
        print(f"calibrated: corr >= {min_corr:.2f}")
    coverage_rows = [row(min_corr, c) for c in COVERAGE_GRID]
    print(f"\ncoverage threshold, at correlation {min_corr:.2f}:")
    print_rows(coverage_rows)

    by_work: dict[str, list[tuple[float, Scored]]] = defaultdict(list)
    for r in passing(real, min_corr, args.min_coverage, args.min_anchors):
        ok = r.accepted(min_corr, args.min_coverage)
        by_work[r.job.key_a.split("_")[0]].append((float(np.median(r.corr[ok])), r))
    chosen = [r for work in sorted(by_work, key=int)
              for r in select_pairs(by_work[work], args.kept_per_song)]
    if not chosen:
        raise SystemExit("no pair survives these thresholds")

    counts = sorted(Counter(r.job.key_a.split("_")[0] for r in chosen).values())
    recordings = {k for r in chosen for k in (r.job.key_a, r.job.key_b)}
    summary = {
        "pairs": len(chosen),
        "works": len(counts),
        "works_in_manifest": len({t.song_id for t in all_tracks}),
        "recordings": len(recordings),
        "pairs_per_work_median": counts[len(counts) // 2],
        "works_below_5_pairs": sum(c < 5 for c in counts),
        "works_at_cap": sum(c == args.kept_per_song for c in counts),
        "median_anchors_per_pair": float(np.median(
            [r.accepted(min_corr, args.min_coverage).sum() for r in chosen])),
    }
    print(f"\n[{out_name}] after the cap of {args.kept_per_song} pairs per work:")
    for name, value in summary.items():
        print(f"  {name:26s} {value}")

    if args.dry_run:
        print("dry run: nothing written")
        return

    relative_dir = Path("alignments_strict") / out_name
    if (args.data_root / relative_dir).exists():  # only ever this script's output
        shutil.rmtree(args.data_root / relative_dir)
    (args.data_root / relative_dir).mkdir(parents=True)
    pairs = [
        write_pair(args.data_root, relative_dir, r, min_corr, args.min_coverage)
        for r in chosen
    ]
    out_dir = manifest_dir(args.data_root, out_name)
    write_jsonl(out_dir / "tracks.jsonl", all_tracks)
    write_jsonl(out_dir / "pairs.jsonl", pairs)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    with open(out_dir / "filter.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "settings": settings | {"min_corr_used": min_corr},
                "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                "candidates": len(jobs),
                "dropped": dict(dropped),
                "corr_table": corr_rows,
                "coverage_table": coverage_rows,
                "summary": summary,
            },
            f,
            indent=1,
        )
    print(f"wrote {out_dir}/ and {args.data_root / relative_dir}/")


if __name__ == "__main__":
    main()
