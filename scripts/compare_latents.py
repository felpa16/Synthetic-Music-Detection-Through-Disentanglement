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

each on two views of the tokens:

  all8   the 8 tokens flattened, 2048-d: what train_flow.py feeds the flow
  mean   their average, 256-d: the only part the contrastive losses trained

Reported: AUROC of human against synthetic songs (song = min over windows), and
paired bootstrap intervals for the comparisons that matter (human resampled by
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
        --data-root $DATA --bucket $BUCKET
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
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
    "new style": ("new", None),
    "new style | old": ("new", "old"),
    "new style | new": ("new", "new"),
    "old style": ("old", None),
    "old style | old": ("old", "old"),
}
QUESTIONS = (  # (arm, reference, what the difference answers)
    ("new style | old", "new style", "does conditioning on the old content help?"),
    ("new style | old", "new style | new", "is the old content better than the new?"),
    ("new style | old", "old style | old", "does the new style help?"),
    ("new style", "old style", "does the new style help, without content?"),
)
VIEWS = ("all8", "mean")


# --------------------------------------------------------------------------
# Caching the tokens
# --------------------------------------------------------------------------


class Encoders:
    """MERT once, then both frozen encoders: (B, L) -> (B, 4 * n_tokens, token_dim)."""

    def __init__(self, old: Path, new: Path, device: torch.device) -> None:
        self.device = device
        self.models, configs = [], []
        for path in (old, new):
            model, config = load_frozen_encoder(path, device)
            self.models.append(model)
            configs.append(config)
        a, b = configs
        if a.mert.model_name != b.mert.model_name or a.bottleneck != b.bottleneck:
            raise SystemExit("the two encoders differ in MERT model or token shape")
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
    parser.add_argument("--out", type=Path, help="default: {cache}/comparison.json")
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

    device = pick_device(args.device)
    loaded: list[Encoders] = []

    def encoders() -> Encoders:  # built only if something is left to cache
        if not loaded:
            loaded.append(Encoders(args.old, args.new, device))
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
    human = np.array([r["source"] == em.HUMAN for r in rows])
    pools = {"all": list(args.generators)}
    print(f"\n{len(train)} training windows; {len(test)} evaluation windows, "
          f"{args.human_split} vs. {', '.join(args.generators)}")

    results, tables = [], {}
    for view in VIEWS:
        alone: dict[str, np.ndarray] = {}
        for arm, (style_from, content_from) in ARMS.items():
            z, z_test = standardized(features(train, style_from, "style", view),
                                     features(test, style_from, "style", view), device)
            explained = None
            if content_from is None:
                mean, cov = joint_moments([z])
                chol = torch.linalg.cholesky(shrink(cov, args.shrinkage))
                q = mahalanobis(z_test, mean, chol)
                scores = log_norm(chol) - 0.5 * q.cpu().numpy()
                alone[style_from] = scores
            else:
                c, c_test = standardized(features(train, content_from, "content", view),
                                         features(test, content_from, "content", view), device)
                fit = fit_joint(z, c, args.shrinkage)
                q = residual_q(z_test, c_test, fit)
                scores = log_norm(fit.chol_cond) - 0.5 * q.cpu().numpy()
                explained = fit.explained
            metrics, table = tt.detection(rows, scores, args.generators, pools, args.fpr)
            tables[view, arm] = table
            results.append({"view": view, "arm": arm, "auroc": metrics,
                            "explained": explained, "scores": scores})
        for r in results:  # both "alone" arms are fitted by now
            style_from, content_from = ARMS[r["arm"]]
            if r["view"] == view and content_from is not None:
                r["content_gain"] = float((r["scores"] - alone[style_from])[human].mean())

    columns = [*args.generators, "all", "window", "flagged"]
    print(f"\nAUROC, song = min over windows. window = window level; flagged = synthetic "
          f"songs below the {args.fpr:.0%} human quantile")
    print(f"{'view':6s}{'arm':18s}" + "".join(f"{c:>12s}" for c in columns)
          + f"{'content gain':>14s}")
    for r in results:
        gain = f"{r['content_gain']:+14.1f}" if "content_gain" in r else f"{'':14s}"
        print(f"{r['view']:6s}{r['arm']:18s}"
              + "".join(f"{r['auroc'][c]:12.3f}" for c in columns) + gain)

    work_of = emp.work_of(args.data_root, args.human_split) or {}
    songs = tables[VIEWS[0], "new style"][em.HUMAN]["songs"]
    members = tt.unit_members([str(work_of.get(s, s.split("_")[0])) for s in songs])
    by_arm = {(r["view"], r["arm"]): r["auroc"]["all"] for r in results}
    print("\nPaired differences in pooled AUROC, 95 % bootstrap interval")
    deltas = []
    for view in VIEWS:
        for arm, reference, question in QUESTIONS:
            low, high = tt.paired_delta(tables[view, reference], tables[view, arm], members,
                                        pools, args.bootstrap, args.seed)["all"]
            delta = by_arm[view, arm] - by_arm[view, reference]
            deltas.append({"view": view, "arm": arm, "reference": reference,
                           "delta": delta, "ci95": [low, high]})
            print(f"{view:6s}{delta:+.3f} [{low:+.3f}, {high:+.3f}]  "
                  f"{arm} - {reference}: {question}")

    out = args.out or args.cache / "comparison.json"
    report = {
        "old": str(args.old), "new": str(args.new), "human_split": args.human_split,
        "generators": args.generators, "train_windows": len(train),
        "shrinkage": args.shrinkage, "fpr": args.fpr, "seed": args.seed,
        "arms": [{k: v for k, v in r.items() if k != "scores"} for r in results],
        "differences": deltas,
    }
    out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
