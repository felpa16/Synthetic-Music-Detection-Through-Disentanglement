#!/usr/bin/env python3
"""Which style and content tokens should the flow use? Gaussians decide, cheaply.

Two encoder checkpoints, --old and --new (mqa-w100 and d-strict70). Every window
goes through MERT once and through both encoders, and the tokens are cached. Then
full-covariance Gaussians are fitted in closed form on human training windows:

  new style              log p(s_new)
  new style | old        log p(s_new | c_old)    the mix merge_encoders.py builds
  new style | new        log p(s_new | c_new)
  old style              log p(s_old)
  old style | old        log p(s_old | c_old)    the tokens flow-mqa-w100 used
  both styles            log p(s_old, s_new)     one joint Gaussian, 4096-d

each on two views of the tokens:

  all8   the 8 tokens flattened, 2048-d: what train_flow.py feeds the flow
  mean   their average, 256-d: the only part the contrastive losses trained

and, with --mert-checkpoint, the detector to beat:

  MERT-only              the same Gaussian on time-pooled MERT, mixed with that
                         checkpoint's 25 layer weights, from the pooled caches.
                         Same evaluation windows. Same training tracks and as
                         many windows of each, but at other positions: that
                         cache cut 4 windows per track, this one 2.

Reported, with song = mean and song = min over windows: AUROC of human against
synthetic songs, and paired bootstrap intervals for the comparisons that matter (human resampled by
work, generators by song). "content gain" is log p(s | c) - log p(s) per window
on the held-out humans, in nats: at or below 0, the content tokens predict
nothing about the style tokens beyond the training set.

These Gaussians are linear and full-covariance. The "Gaussian" column of
evaluate_mom.py is diagonal, with a network for the conditioning, so the
numbers are not comparable with the 0.733 of experiments.md section 10; nor is
val50 with test50. Compare rows of this table only.

Selection rule (experiments.md section 12): choices are made on the dev
generators against val50. The others are not even loaded by default, and test50
is refused.

Resumable: a finished cache is reused if its settings match.

Example:
    python scripts/compare_latents.py --old checkpoints/mqa-w100/best.pt \\
        --new checkpoints/d-strict70/best.pt --cache $CACHE/latents-mqa-d70 \\
        --data-root $DATA --bucket $BUCKET \\
        --mert-checkpoint checkpoints/mert-flow-unfrozen/mert_flow_last.pt \\
        --mert-train-cache $CACHE/train --mert-eval-cache $CACHE/eval-val50
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR.parent))

import evaluate_mert_probe as emp  # noqa: E402
import evaluate_mom as em  # noqa: E402
import trim_tau as tt  # noqa: E402
from cache_pooled_mert import WindowList, plan_windows  # noqa: E402
from chroma_condition import (  # noqa: E402
    fit_joint,
    joint_moments,
    log_norm,
    mahalanobis,
    residual_q,
    shrink,
)
from consolidate import file_sha256  # noqa: E402
from shs100k_meta import DEFAULT_DATA_ROOT  # noqa: E402
from src.data.codec import parse_chain  # noqa: E402
from src.data.manifest import read_tracks  # noqa: E402
from src.data.pooled_cache import PooledCache, shard_done, write_shard  # noqa: E402
from src.data.windows import WindowConfig  # noqa: E402
from src.models import MertExtractor  # noqa: E402
from src.training import pick_device  # noqa: E402
from track_mom import song_loader  # noqa: E402
from train_flow import load_frozen_encoder  # noqa: E402

# Order of the token blocks in a cached row.
SLOTS = (("old", "content"), ("old", "style"), ("new", "content"), ("new", "style"))
ARMS = {  # name -> (style from, content from)
    "new style": (("new",), None),
    "new style | old": (("new",), "old"),
    "new style | new": (("new",), "new"),
    "old style": (("old",), None),
    "old style | old": (("old",), "old"),
    "both styles": (("old", "new"), None),
}
MERT = "MERT-only"
QUESTIONS = (  # (arm, reference, what the difference answers)
    ("both styles", MERT, "do the two styles beat MERT-only?"),
    ("both styles", "old style", "does the new style add to the old?"),
    ("both styles", "new style", "does the old style add to the new?"),
    ("old style", MERT, "does the old style alone beat MERT-only?"),
    ("new style", MERT, "does the new style alone beat MERT-only?"),
    ("new style | old", "old style | old", "does the mix beat the old pair?"),
)
AGGREGATIONS = ("mean", "min")  # of a song's windows
VIEWS = ("all8", "mean")


# --------------------------------------------------------------------------
# Caching the tokens
# --------------------------------------------------------------------------


class Encoders:
    """MERT once, then each frozen encoder in turn.

    (B, L) -> (B, 2 * n_encoders * n_tokens, token_dim): content, style, per encoder.
    """

    def __init__(self, checkpoints: list[Path], device: torch.device) -> None:
        self.device = device
        self.models, configs = [], []
        for path in checkpoints:
            model, config = load_frozen_encoder(path, device)
            self.models.append(model)
            configs.append(config)
        a = configs[0]
        if any(a.mert.model_name != b.mert.model_name or a.bottleneck != b.bottleneck
               for b in configs[1:]):
            raise SystemExit("the encoders differ in MERT model or token shape")
        self.mert = MertExtractor(a.mert).to(device)
        self.micro_batch = a.mert.micro_batch
        self.autocast = (torch.autocast("cuda", dtype=torch.bfloat16)
                         if device.type == "cuda" else nullcontext())

    @torch.no_grad()
    def __call__(self, waves: torch.Tensor) -> np.ndarray:
        out = []
        for chunk in waves.to(self.device).split(self.micro_batch):
            with self.autocast:  # as train_flow.encode_windows
                hidden = self.mert(chunk)
                blocks = []
                for model in self.models:
                    blocks += model.encode_mixes(*model.mix(hidden))
            out.append(torch.cat([b.float() for b in blocks], dim=1).cpu())
        return torch.cat(out).numpy()


def open_cache_dir(root: Path, meta: dict) -> None:
    """Create a cache directory, or check that the one there has these settings."""
    root.mkdir(parents=True, exist_ok=True)
    path = root / "meta.json"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        changed = [k for k, v in meta.items() if previous.get(k) != v]
        if changed:
            raise SystemExit(f"{root} was cached with different {', '.join(changed)}; "
                             "use another --cache")
    path.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")


def cache_train(root: Path, args, encoders, identity: dict) -> None:
    items = plan_windows(read_tracks(args.data_root, args.train_split), args.window_seconds,
                         args.windows_per_track, args.max_tracks, args.seed)
    open_cache_dir(root, identity | {
        "split": args.train_split, "windows_per_track": args.windows_per_track,
        "max_tracks": args.max_tracks, "seed": args.seed, "shard_size": args.shard_size,
        "n_windows_planned": len(items),
    })
    n_shards = (len(items) + args.shard_size - 1) // args.shard_size
    todo = [i for i in range(n_shards) if not shard_done(root, i)]
    print(f"training tokens: {len(items)} windows in {n_shards} shards, {len(todo)} to do")
    window = WindowConfig(window_seconds=args.window_seconds)
    started, n_done, n_failed = time.time(), 0, 0
    for position, shard in enumerate(todo, 1):
        chunk = items[shard * args.shard_size : (shard + 1) * args.shard_size]
        loader = DataLoader(WindowList(chunk, args.data_root, window),
                            batch_size=args.batch, num_workers=args.num_workers)
        blocks, rows = [], []
        for batch in loader:
            ok = batch["ok"]
            for error in [e for e in batch["error"] if e][: max(0, 3 - n_failed)]:
                print(f"decode failed: {error}")
            n_failed += int((~ok).sum())
            if ok.any():
                blocks.append(encoders()(batch["wave"][ok]))
                rows += [{"key": chunk[i]["key"], "start": chunk[i]["start"]}
                         for i in batch["index"][ok].tolist()]
        if not rows:
            raise SystemExit(f"every window of shard {shard} failed; check --data-root")
        write_shard(root, shard, np.concatenate(blocks), rows)
        n_done += len(rows)
        rate = n_done / (time.time() - started)
        left = (len(todo) - position) * args.shard_size / rate / 60
        print(f"  shard {position}/{len(todo)}: {rate:.1f} windows/s, about {left:.0f} min "
              f"left, {n_failed} failed")


def cache_eval(root: Path, args, encoders, identity: dict) -> None:
    open_cache_dir(root, identity | {
        "human_split": args.human_split, "generators": list(args.generators),
        "per_source": args.per_source, "windows_per_song": args.windows_per_song,
        "seed": args.seed,
    })
    if shard_done(root, 0):
        print(f"evaluation tokens: reused {root}")
        return
    s3 = None
    if args.mom_root is None:
        from src.s3 import S3

        s3 = S3(args.bucket, args.region)
    groups = [em.human_songs(args.data_root, args.human_split, args.window_seconds)]
    for generator in args.generators:
        _, songs = (em.mom_songs_local(args.mom_root, generator) if s3 is None
                    else em.mom_songs_s3(s3, args.mom_prefix, generator))
        groups.append(songs)
    # the same songs evaluate_mom.py and the --track-metrics cache score
    groups = [em.deterministic_sample(g, args.per_source, args.seed) for g in groups]
    todo = em.interleave(groups)
    opener = em.AudioOpener(args.data_root, s3, args.human_audio_key,
                            args.mom_root is not None, None)
    load = song_loader(opener, WindowConfig(window_seconds=args.window_seconds),
                       args.windows_per_song)
    print(f"evaluation tokens: {len(todo)} songs")
    blocks, rows, failures = [], [], []
    for i, loaded in enumerate(em.prefetch(load, todo, args.fetch_workers), 1):
        if loaded.error is not None:
            failures.append(f"{loaded.song.source}/{loaded.song.song_id}: {loaded.error}")
            continue
        if not loaded.waves:
            failures.append(f"{loaded.song.source}/{loaded.song.song_id}: too short")
            continue
        blocks.append(encoders()(torch.stack(loaded.waves)))
        rows += [{"source": loaded.song.source, "song": loaded.song.song_id, "start": s}
                 for s in loaded.starts]
        if i % 100 == 0:
            print(f"  {i}/{len(todo)} songs")
    for line in failures[:5]:
        print(f"  failed: {line}")
    counts = {s: len({r["song"] for r in rows if r["source"] == s})
              for s in (em.HUMAN, *args.generators)}
    print(f"  songs scored: {counts}; {len(failures)} failed")
    if min(counts.values()) == 0:
        raise SystemExit("a source has no songs; see the errors above")
    write_shard(root, 0, np.concatenate(blocks), rows)


# --------------------------------------------------------------------------
# Gaussians
# --------------------------------------------------------------------------


def load_tokens(cache: PooledCache) -> torch.Tensor:
    """(n, 4, n_tokens, token_dim) fp32 on the CPU."""
    data = torch.from_numpy(np.concatenate([np.asarray(a) for a in cache.arrays])).float()
    return data.view(len(data), len(SLOTS), -1, data.shape[-1])


def features(tokens: torch.Tensor, who: str, branch: str, view: str) -> torch.Tensor:
    block = tokens[:, SLOTS.index((who, branch))]
    return block.flatten(1) if view == "all8" else block.mean(1)


def style_features(tokens: torch.Tensor, sources: tuple[str, ...], view: str) -> torch.Tensor:
    return torch.cat([features(tokens, who, "style", view) for who in sources], dim=1)


def window_key(row: dict) -> tuple[str, str, float]:
    return row["source"], row["song"], round(float(row["start"]), 3)


def mert_features(args, train_rows: list[dict], test_rows: list[dict], device: torch.device
                  ) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """MERT-only features: (training (n, 1024), evaluation (m, 1024), kept (m,)).

    `kept` indexes test_rows: the windows of songs the MERT cache holds whole.
    """
    from train_mert_flow import load_mert_flow

    model, config, checkpoint = load_mert_flow(args.mert_checkpoint, device)
    pooled = PooledCache(args.mert_train_cache)
    eval_meta = json.loads((args.mert_eval_cache / "meta.json").read_text(encoding="utf-8"))
    for name, meta in (("training", pooled.meta), ("evaluation", eval_meta)):
        if meta["model_name"] != config.mert.model_name or \
                float(meta["window_seconds"]) != args.window_seconds:
            raise SystemExit(f"the MERT {name} cache has another model or window length")
        if parse_chain(meta.get("codec")) or parse_chain(checkpoint.get("codec")):
            raise SystemExit("the token caches hold original audio; so must the MERT ones")

    @torch.no_grad()
    def mixed(chunk: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(np.array(chunk, dtype=np.float32)).to(device)
        return model.features(x).float().cpu()

    # evaluation: the same windows, found by (source, song, start)
    array = np.load(args.mert_eval_cache / "pooled.npy", mmap_mode="r")
    with open(args.mert_eval_cache / "windows.jsonl", encoding="utf-8") as f:
        position = {window_key(json.loads(line)): i
                    for i, line in enumerate(line for line in f if line.strip())}
    absent = {(r["source"], r["song"]) for r in test_rows if window_key(r) not in position}
    kept = np.array([i for i, r in enumerate(test_rows)
                     if (r["source"], r["song"]) not in absent], dtype=int)
    if len(kept) < 0.95 * len(test_rows):
        raise SystemExit(f"{len(absent)} evaluation songs are not in {args.mert_eval_cache} with "
                         "the same windows; was it built with the same seed and split?")
    if absent:
        print(f"note: {len(absent)} songs missing from the MERT cache, left out of every arm")
    where = np.array([position[window_key(test_rows[i])] for i in kept])
    test = torch.cat([mixed(array[where[i : i + 512]]) for i in range(0, len(where), 512)])

    # training: the same tracks, as many windows of each
    by_track: dict[str, list[int]] = {}
    for i, row in enumerate(pooled.rows()):
        by_track.setdefault(row["key"], []).append(i)
    rng = np.random.default_rng(args.seed)
    wanted = Counter(row["key"] for row in train_rows)
    picked = [int(i) for key in sorted(wanted) if key in by_track
              for i in rng.choice(by_track[key], min(wanted[key], len(by_track[key])),
                                  replace=False)]
    print(f"MERT-only: {len(picked)} training windows, tracks "
          f"{sum(k in by_track for k in wanted)} of {len(wanted)} found in the MERT cache")
    if len(picked) < 0.95 * len(train_rows):
        raise SystemExit("too few of the training tracks are in the MERT training cache")
    index = np.sort(np.array(picked))
    train = torch.cat([mixed(pooled.gather(index[i : i + 512]))
                       for i in range(0, len(index), 512)])
    return train, test, kept


def gaussian_scores(z: torch.Tensor, z_test: torch.Tensor, shrinkage: float) -> np.ndarray:
    mean, cov = joint_moments([z])
    chol = torch.linalg.cholesky(shrink(cov, shrinkage))
    return log_norm(chol) - 0.5 * mahalanobis(z_test, mean, chol).cpu().numpy()


def aggregated(table: dict, how: str) -> dict:
    """A song table whose "min" entry holds `how`: trim_tau's helpers read "min"."""
    return {source: {**entry, "min": entry[how]} for source, entry in table.items()}


def detection(table: dict, generators: list[str], fpr: float) -> dict[str, float]:
    """AUROC per generator and pooled, and the share flagged, of an aggregated table."""
    human = table[em.HUMAN]["min"]
    out = {g: em.auroc(human, table[g]["min"]) for g in generators}
    out["all"] = em.auroc(human, np.concatenate([table[g]["min"] for g in generators]))
    out["flagged"] = tt.tpr_at_fpr(table, generators, fpr)
    return out


def standardized(train: torch.Tensor, test: torch.Tensor, device: torch.device):
    mean, std = train.mean(0), train.std(0).clamp_min(1e-5)
    return ((train - mean) / std).to(device), ((test - mean) / std).to(device)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--old", type=Path, required=True, help="e.g. mqa-w100")
    parser.add_argument("--new", type=Path, required=True, help="e.g. d-strict70")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out", type=Path, help="default: {cache}/comparison_styles.json")
    # training windows
    parser.add_argument("--train-split", default="train_w100")
    parser.add_argument("--max-tracks", type=int, default=20000)
    parser.add_argument("--windows-per-track", type=int, default=2)
    parser.add_argument("--window-seconds", type=float, default=20.0)
    parser.add_argument("--shard-size", type=int, default=4096)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--batch", type=int, default=8)
    # evaluation songs
    parser.add_argument("--human-split", default="val50")
    parser.add_argument("--generators", nargs="+", default=list(tt.DEV))
    parser.add_argument("--per-source", type=int, default=300)
    parser.add_argument("--windows-per-song", type=int, default=4)
    parser.add_argument("--bucket", default=os.environ.get("BUCKET", "songs-and-mert-features"))
    parser.add_argument("--region", default=None)
    parser.add_argument("--mom-prefix", default="mom")
    parser.add_argument("--mom-root", type=Path, default=None,
                        help="local MoM mirror instead of S3")
    parser.add_argument("--human-audio-key", default=None,
                        help="S3 key template for human tracks not on disk, as evaluate_mom.py")
    parser.add_argument("--fetch-workers", type=int, default=8)
    # the MERT-only reference
    parser.add_argument("--mert-checkpoint", type=Path,
                        help="train_mert_flow.py checkpoint; without it, no MERT-only arm")
    parser.add_argument("--mert-train-cache", type=Path, help="cache_pooled_mert.py cache")
    parser.add_argument("--mert-eval-cache", type=Path, help="track_mom.py cache, eval-val50")
    # fit and report
    parser.add_argument("--shrinkage", type=float, default=0.01)
    parser.add_argument("--fpr", type=float, default=0.05)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    if args.human_split == "test50":
        raise SystemExit("this script chooses a configuration; test50 is not for that")

    mert_paths = (args.mert_checkpoint, args.mert_train_cache, args.mert_eval_cache)
    if any(mert_paths) and not all(mert_paths):
        raise SystemExit("--mert-checkpoint, --mert-train-cache and --mert-eval-cache go together")
    for path in filter(None, mert_paths):
        if not path.exists():
            raise SystemExit(f"no {path}")

    device = pick_device(args.device)
    loaded: list[Encoders] = []

    def encoders() -> Encoders:  # built only if something is left to cache
        if not loaded:
            loaded.append(Encoders([args.old, args.new], device))
        return loaded[0]

    identity = {"old_sha256": file_sha256(args.old), "new_sha256": file_sha256(args.new),
                "window_seconds": args.window_seconds, "slots": [list(s) for s in SLOTS]}
    # evaluation first: it is the shorter one, and it needs S3
    cache_eval(args.cache / "eval", args, encoders, identity)
    cache_train(args.cache / "train", args, encoders, identity)
    loaded.clear()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    train_cache, eval_cache = PooledCache(args.cache / "train"), PooledCache(args.cache / "eval")
    train, test = load_tokens(train_cache), load_tokens(eval_cache)
    rows = eval_cache.rows()
    mert_train = mert_test = None
    if args.mert_checkpoint:
        mert_train, mert_test, kept = mert_features(args, train_cache.rows(), rows, device)
        test, rows = test[torch.from_numpy(kept)], [rows[i] for i in kept]
    human = np.array([r["source"] == em.HUMAN for r in rows])
    print(f"\n{len(train)} training windows; {len(test)} evaluation windows, "
          f"{args.human_split} vs. {', '.join(args.generators)}")

    # window scores of every arm: (view, arm) -> (n_windows,)
    scores: dict[tuple[str, str], np.ndarray] = {}
    gains: dict[tuple[str, str], float] = {}
    if mert_train is not None:
        scores["-", MERT] = gaussian_scores(
            *standardized(mert_train, mert_test, device), args.shrinkage)
    for view in VIEWS:
        for arm, (styles, content_from) in ARMS.items():
            z, z_test = standardized(style_features(train, styles, view),
                                     style_features(test, styles, view), device)
            if content_from is None:
                scores[view, arm] = gaussian_scores(z, z_test, args.shrinkage)
                continue
            c, c_test = standardized(features(train, content_from, "content", view),
                                     features(test, content_from, "content", view), device)
            fit = fit_joint(z, c, args.shrinkage)
            q = residual_q(z_test, c_test, fit).cpu().numpy()
            scores[view, arm] = log_norm(fit.chol_cond) - 0.5 * q
        for arm, (styles, content_from) in ARMS.items():
            if content_from is not None:
                alone = scores[view, f"{styles[0]} style"]
                gains[view, arm] = float((scores[view, arm] - alone)[human].mean())

    songs = {k: emp.song_scores(rows, v, set()) for k, v in scores.items()}
    work_of = emp.work_of(args.data_root, args.human_split) or {}
    members = tt.unit_members([str(work_of.get(s, s.split("_")[0]))
                               for s in songs["all8", "new style"][em.HUMAN]["songs"]])
    pools = {"all": list(args.generators)}
    columns = [*args.generators, "all", "flagged"]
    results, deltas = [], []
    for how in AGGREGATIONS:
        tables = {k: aggregated(t, how) for k, t in songs.items()}
        metrics = {k: detection(t, args.generators, args.fpr) for k, t in tables.items()}
        print(f"\n=== song = {how} over windows ===")
        print(f"AUROC; flagged = synthetic songs below the {args.fpr:.0%} human quantile")
        print(f"{'view':6s}{'arm':18s}" + "".join(f"{c:>12s}" for c in columns)
              + f"{'content gain':>14s}")
        for (view, arm), m in metrics.items():
            gain = f"{gains[view, arm]:+14.1f}" if (view, arm) in gains else ""
            print(f"{view:6s}{arm:18s}" + "".join(f"{m[c]:12.3f}" for c in columns) + gain)
            results.append({"song": how, "view": view, "arm": arm, "auroc": m,
                            "content_gain": gains.get((view, arm))})
        print("paired differences in pooled AUROC, 95 % bootstrap interval")
        for view in VIEWS:
            for arm, reference, question in QUESTIONS:
                ref = ("-", MERT) if reference == MERT else (view, reference)
                if ref not in tables:
                    continue
                low, high = tt.paired_delta(tables[ref], tables[view, arm], members, pools,
                                            args.bootstrap, args.seed)["all"]
                delta = metrics[view, arm]["all"] - metrics[ref]["all"]
                deltas.append({"song": how, "view": view, "arm": arm, "reference": reference,
                               "delta": delta, "ci95": [low, high]})
                print(f"{view:6s}{delta:+.3f} [{low:+.3f}, {high:+.3f}]  "
                      f"{arm} - {reference}: {question}")

    out = args.out or args.cache / "comparison_styles.json"
    report = {
        "old": str(args.old), "new": str(args.new), "human_split": args.human_split,
        "generators": args.generators, "train_windows": len(train),
        "shrinkage": args.shrinkage, "fpr": args.fpr, "seed": args.seed,
        "mert_checkpoint": str(args.mert_checkpoint) if args.mert_checkpoint else None,
        "arms": results,
        "differences": deltas,
    }
    out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
