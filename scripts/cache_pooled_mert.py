#!/usr/bin/env python3
"""Cache time-pooled MERT hidden states for the MERT-only flow baseline.

For every track of a split, K windows of S seconds (K equal slices, each window
centred in its slice: the same placement evaluate_mom.py scores) are decoded,
run through frozen MERT-v1-330M, and all 25 hidden states are mean-pooled over
time. Rows are (25, 1024) fp16, ~51 KB per window: 4 windows of ~50k train
tracks come to ~10 GB.

All 25 layers are kept, unmixed, because pooling commutes with the layer mix:
the frozen and the unfrozen arm of scripts/train_mert_flow.py both train from
this one cache.

Track order is shuffled with --seed before sharding, so a partial cache (or
--max-tracks) is a random sample rather than the first works of the manifest.

--codec re-encodes every window through a codec chain before MERT
(src/data/codec.py). Two users:
  * the supervised probe (train_mert_probe.py, experiments.md section 13): with
    the same chain on the MoM cache, both classes reach MERT with the same last
    codec. A probe needs a few thousand human tracks, not the whole split, so
    pair it with --max-tracks;
  * the flow's codec-matched arm (train_mert_flow.py, evaluate_mert_flow.py,
    section 15): a flow trained on human audio through the chain that both
    classes go through at evaluation. Compare it with a flow trained on the
    same tracks as original audio: the same --max-tracks and --seed without
    --codec select the same tracks.
Resumable: finished shards are skipped, and the run refuses to extend a cache
built with different settings.

--aligned-anchors N caches cover pairs instead: both 20 s windows around N points
of each pair's alignment (rows then also carry pair, anchor and side). It is what
train_content_probe.py reads. Use it on a filter_covers.py manifest: its alignment
files hold only the points whose two windows passed the correlation threshold,
which the cache records as min_corr. With N = 1 and seed 0 these are exactly the
windows scripts/evaluate_encoder.py scores on the same split.

--style-val caches the held-out same-album pairs of a build_style_manifest.py
manifest, on the windows train.validate_style() scores. train_content_probe.py
--style-cache measures with them how much style an embedding keeps.

Examples:
    python scripts/cache_pooled_mert.py --split train --out-dir cache/pooled/train --data-root $DATA
    python scripts/cache_pooled_mert.py --split val50 --out-dir cache/pooled/val50 --data-root $DATA
    # human side of the probe's common-codec arm
    python scripts/cache_pooled_mert.py --split train --max-tracks 8000 --codec mp3:64k \
        --out-dir cache/pooled/train-mp3-64k --data-root $DATA
    # aligned cover windows, for train_content_probe.py
    python scripts/cache_pooled_mert.py --split val50_strict --aligned-anchors 1 \\
        --out-dir cache/pooled/val50-strict70 --data-root $DATA
    python scripts/cache_pooled_mert.py --split train_w100_strict --style-val \\
        --out-dir cache/pooled/style-val --data-root $DATA
    # local smoke run
    python scripts/cache_pooled_mert.py --split val --out-dir /tmp/pc --max-tracks 2 \\
        --windows-per-track 1 --window-seconds 5 --device cpu --num-workers 0
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR.parent))

from evaluate_mom import window_starts  # noqa: E402
from shs100k_meta import DEFAULT_DATA_ROOT  # noqa: E402
from src.config import MertConfig  # noqa: E402
from src.data.codec import Chain, chain_name, check_encoders, decode_window_through, parse_chain  # noqa: E402
from src.data.manifest import (  # noqa: E402
    manifest_dir,
    read_pairs,
    read_style_pairs,
    read_tracks,
)
from src.data.pooled_cache import shard_done, write_shard  # noqa: E402
from src.data.windows import (  # noqa: E402
    AlignedPairDataset,
    StyleEvalDataset,
    WindowConfig,
    _clamped_start,
)
from src.models.mert import MertExtractor  # noqa: E402
from src.models.mert_flow import pool_layers  # noqa: E402
from src.training import pick_device  # noqa: E402

# Settings a cache is extended under only if they match.
IDENTITY = ("split", "window_seconds", "windows_per_track", "max_tracks", "seed",
            "model_name", "shard_size", "codec", "aligned_anchors", "min_corr",
            "style_val")


class WindowList(Dataset):
    """(audio path, start) -> decoded window; failures come back flagged."""

    def __init__(self, items: list[dict], data_root: Path, config: WindowConfig, codec: Chain = ()) -> None:
        self.items = items
        self.data_root = data_root
        self.config = config
        self.codec = codec

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict:
        item = self.items[index]
        path = self.data_root / item["audio"]
        try:
            wave = decode_window_through(path, item["start"], self.config, self.codec)
            ok, error = True, ""
        except Exception as exc:  # noqa: BLE001 - one unreadable file must not stop a 4-hour run
            wave = torch.zeros(self.config.window_samples)
            ok = False
            stderr = getattr(exc, "stderr", b"") or b""
            error = f"{path}: {stderr.decode(errors='replace').strip() or exc!r}"
        return {"wave": wave, "index": index, "ok": ok, "error": error}


def plan_windows(tracks, window_seconds: float, per_track: int, max_tracks: int, seed: int) -> list[dict]:
    tracks = sorted((t for t in tracks if t.duration >= window_seconds), key=lambda t: t.key)
    random.Random(seed).shuffle(tracks)
    if max_tracks:
        tracks = tracks[:max_tracks]
    return [
        {"key": t.key, "audio": t.audio, "start": start}
        for t in tracks
        for start in window_starts(t.duration, window_seconds, per_track)
    ]


def plan_aligned(dataset: AlignedPairDataset, anchors: int, seed: int) -> list[dict]:
    """Both windows of every aligned cover pair, at `anchors` points of its path.

    The first pass repeats train.py's validation draw for draw: build_val_loader's
    seeded pair order, and one random anchor per pair from a stream seeded with
    the same number. Later passes continue that stream; a point drawn twice for
    the same pair is kept once.
    """
    order = torch.randperm(
        len(dataset), generator=torch.Generator().manual_seed(seed)
    ).tolist()
    random.seed(seed)
    items, seen = [], set()
    for anchor in range(anchors):
        for index in order:
            pair = dataset.pairs[index]
            centers = dataset._anchor(pair)
            if (index, centers) in seen:
                continue
            seen.add((index, centers))
            for side, key, center in zip("ab", (pair.key_a, pair.key_b), centers):
                start = _clamped_start(
                    center, dataset.durations[key], dataset.config.window_seconds
                )
                items.append({
                    "key": key, "audio": dataset.audio_paths[key], "start": start,
                    "pair": index, "anchor": anchor, "side": side,
                })
    return items


def plan_style_val(dataset: StyleEvalDataset) -> list[dict]:
    """Both centred windows of every held-out same-album pair, as StyleEvalDataset cuts them."""
    items = []
    for index, pair in enumerate(dataset.pairs):
        for side, key in (("a", pair.key_a), ("b", pair.key_b)):
            track = dataset.tracks[key]
            start = _clamped_start(
                track.duration / 2.0, track.duration, dataset.config.window_seconds
            )
            items.append({
                "key": key, "audio": track.audio, "start": start, "pair": index,
                "side": side, "performer": pair.performer,
            })
    return items


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--split", required=True, help="manifest split, e.g. train, val50")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--window-seconds", type=float, default=20.0)
    parser.add_argument("--windows-per-track", type=int, default=4)
    parser.add_argument("--max-tracks", type=int, default=0, help="0 = every track")
    parser.add_argument("--aligned-anchors", type=int, default=0,
                        help="cache both windows of the split's aligned cover pairs at this many "
                             "points per pair, instead of evenly spaced windows of every track")
    parser.add_argument("--style-val", action="store_true",
                        help="cache the split's held-out same-album pairs instead")
    parser.add_argument("--codec", default=None,
                        help="codec chain applied to every window before MERT, e.g. mp3:64k "
                             "(src/data/codec.py; default: none)")
    parser.add_argument("--seed", type=int, default=0, help="track-order shuffle")
    parser.add_argument("--shard-size", type=int, default=4096, help="windows per shard")
    parser.add_argument("--batch", type=int, default=8, help="windows per MERT call")
    parser.add_argument("--mert-micro-batch", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4, help="ffmpeg decode workers")
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mert_config = MertConfig(micro_batch=args.mert_micro_batch)
    window = WindowConfig(window_seconds=args.window_seconds, sample_rate=mert_config.sample_rate)
    codec = parse_chain(args.codec)
    check_encoders(codec)

    tracks = read_tracks(args.data_root, args.split)
    min_corr = None  # what filter_covers.py asked of every aligned point, if it ran
    if args.style_val:
        if args.aligned_anchors or args.max_tracks:
            raise SystemExit("--style-val takes no --aligned-anchors and no --max-tracks")
        dataset = StyleEvalDataset(
            read_style_pairs(args.data_root, args.split, held_out=True),
            tracks, args.data_root, window,
        )
        items = plan_style_val(dataset)
        print(f"{len(dataset)} held-out same-album pairs")
    elif args.aligned_anchors:
        filtered = manifest_dir(args.data_root, args.split) / "filter.json"
        if filtered.exists():
            settings = json.loads(filtered.read_text(encoding="utf-8"))["settings"]
            min_corr = settings["min_corr_used"]
        if args.max_tracks:
            raise SystemExit("--max-tracks has no meaning with --aligned-anchors")
        pairs = AlignedPairDataset(
            read_pairs(args.data_root, args.split), tracks, args.data_root, window
        )
        items = plan_aligned(pairs, args.aligned_anchors, args.seed)
        print(f"{len(pairs)} aligned pairs, {len(items) // 2} aligned points, "
              f"window correlation >= {min_corr if min_corr is not None else '(not filtered)'}")
    else:
        items = plan_windows(
            tracks, args.window_seconds, args.windows_per_track, args.max_tracks, args.seed
        )
    n_shards = (len(items) + args.shard_size - 1) // args.shard_size
    meta = {
        "split": args.split,
        "window_seconds": args.window_seconds,
        "windows_per_track": (
            None if args.aligned_anchors or args.style_val else args.windows_per_track
        ),
        "style_val": args.style_val or None,  # None also in older caches
        "aligned_anchors": args.aligned_anchors or None,  # None also in older caches
        "min_corr": min_corr,
        "max_tracks": args.max_tracks,
        "seed": args.seed,
        "model_name": mert_config.model_name,
        "shard_size": args.shard_size,
        "codec": chain_name(codec),
        "sample_rate": mert_config.sample_rate,
        "n_hidden_states": mert_config.n_hidden_states,
        "dim": mert_config.dim,
        "pooling": "time mean, fp32 accumulate, stored fp16",
        "n_windows_planned": len(items),
        "n_tracks": len({i["key"] for i in items}),
        "data_root": str(args.data_root),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = args.out_dir / "meta.json"
    if meta_path.exists():
        previous = json.loads(meta_path.read_text(encoding="utf-8"))
        changed = [k for k in IDENTITY if previous.get(k) != meta[k]]
        if changed:
            raise SystemExit(
                f"{args.out_dir} was cached with different {', '.join(changed)}; "
                "use another --out-dir"
            )
    meta_path.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")

    todo = [i for i in range(n_shards) if not shard_done(args.out_dir, i)]
    print(
        f"{args.split}: {meta['n_tracks']} tracks, {len(items)} windows of "
        f"{args.window_seconds:g} s, {n_shards} shards, {len(todo)} to do, "
        f"codec {chain_name(codec) or 'none'} -> {args.out_dir}"
    )
    if not todo:
        return

    device = pick_device(args.device)
    autocast = (
        torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
    )
    mert = MertExtractor(mert_config).to(device)
    started, n_done, n_failed = time.time(), 0, 0
    for shard in todo:
        chunk = items[shard * args.shard_size : (shard + 1) * args.shard_size]
        loader = DataLoader(
            WindowList(chunk, args.data_root, window, codec),
            batch_size=args.batch, num_workers=args.num_workers,
        )
        pooled, rows = [], []
        for batch in loader:
            ok = batch["ok"]
            for error in [e for e in batch["error"] if e][: max(0, 3 - n_failed)]:
                print(f"decode failed: {error}", flush=True)
            if not ok.any():
                n_failed += len(ok)
                continue
            out = pool_layers(mert, batch["wave"][ok].to(device), mert_config.micro_batch, autocast)
            pooled.append(out.cpu().numpy())
            rows += [
                {k: v for k, v in chunk[i].items() if k != "audio"}
                for i in batch["index"][ok].tolist()
            ]
            n_failed += int((~ok).sum())
            n_done += int(ok.sum())
        if not rows:
            raise SystemExit(
                f"shard {shard + 1}: every window failed to decode; check --data-root "
                f"({args.data_root}) and that ffmpeg is installed"
            )
        write_shard(args.out_dir, shard, np.concatenate(pooled), rows)
        rate = n_done / max(time.time() - started, 1e-9)
        left = sum(
            min(args.shard_size, len(items) - s * args.shard_size) for s in todo if s > shard
        )
        print(
            f"shard {shard + 1}/{n_shards}: {len(rows)} windows  {rate:.1f} windows/s  "
            f"eta {left / max(rate, 1e-9) / 60:.0f} min  failed {n_failed}",
            flush=True,
        )
    print(f"done: {n_done} windows cached, {n_failed} failed to decode")


if __name__ == "__main__":
    main()
