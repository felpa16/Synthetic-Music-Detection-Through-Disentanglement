#!/usr/bin/env python3
"""Cache every representation the disentanglement probes read, one row per window.

Step 3 of experiments.md section 25's plan; train_disentanglement_probes.py reads
the result. Three sets of windows:

  factory      the cover-factory grid (factory_grid.py): --windows-per-track
               windows of each recording under {data-root}/audio/{split}/
  songs        ten held-out songs, each by many performers (splits/song_probe.csv,
               see song_set.py), --windows-per-track windows of each
  hooktheory   the windows fetch_hooktheory.py cut, {data-root}/hooktheory/

and, for each window, with NAME = each checkpoint's folder name:

  NAME/content, NAME/style            the 8 tokens, flattened (2048)
  NAME/content_mix, NAME/style_mix    MERT under that checkpoint's layer weights,
                                      averaged over time (1024): entangled reference
  random/content, random/style        an untrained encoder of the same shape
  chroma                              beat-synchronous chroma statistics: content
                                      by construction
  timbre                              MFCC and spectral statistics: mostly style

MERT runs once per window. Layout: {out}/{set}/shard_XXXXX.npz + .jsonl. A re-run
adds only the windows not cached yet, so it both resumes and picks up audio
downloaded later.

    python scripts/cache_probe_tokens.py --checkpoints checkpoints/mqa-w100/best.pt \\
        checkpoints/d-strict70/best.pt --data-root $DATA --out $CACHE/disentanglement
"""

from __future__ import annotations

import os

# The chroma and MFCC workers are one process per core; BLAS threads on top of
# that only fight each other. Must be set before numpy is imported.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR.parent))

from align_covers import beat_sync_chroma  # noqa: E402
from build_manifest import probe_duration  # noqa: E402
from chroma_condition import describe_track  # noqa: E402
from compare_latents import open_cache_dir  # noqa: E402
from consolidate import file_sha256  # noqa: E402
from evaluate_mom import window_starts  # noqa: E402
from factory_grid import grid_tracks  # noqa: E402
from shs100k_meta import DEFAULT_DATA_ROOT, SPLITS, existing_audio  # noqa: E402
from song_set import read_selection  # noqa: E402
from src.data.windows import WindowConfig, decode_window  # noqa: E402
from src.models import DisentanglementModel, MertExtractor  # noqa: E402
from src.training import pick_device  # noqa: E402
from train_flow import load_frozen_encoder  # noqa: E402

PATCH_BEATS = 16  # chroma_condition.py's default
SETS = ("factory", "songs", "hooktheory")


# --------------------------------------------------------------------------
# Windows
# --------------------------------------------------------------------------


def factory_items(args: argparse.Namespace) -> list[dict]:
    grid = grid_tracks(args.min_performers)
    audio = {}
    for split in SPLITS:
        audio |= {k: p for k, p in existing_audio(args.data_root, split).items() if k in grid}
    keys = sorted(audio)
    with ThreadPoolExecutor(8) as pool:
        durations = list(pool.map(probe_duration, [audio[k] for k in keys]))
    items = [
        {"id": key, "start": start, "path": str(audio[key]),
         "work": grid[key][1].song_id, "performer": grid[key][1].artist}
        for key, duration in zip(keys, durations)
        for start in window_starts(duration, args.window_seconds, args.windows_per_track)
    ]
    print(f"factory: {len(keys)} of {len(grid)} recordings on disk, {len(items)} windows")
    return items


def song_items(args: argparse.Namespace) -> list[dict]:
    selection = read_selection()
    audio = {}
    for split in SPLITS:
        audio |= existing_audio(args.data_root, split)
    chosen = [r for r in selection if r["key"] in audio]
    with ThreadPoolExecutor(8) as pool:
        durations = list(pool.map(probe_duration, [audio[r["key"]] for r in chosen]))
    items = [
        {"id": r["key"], "start": start, "path": str(audio[r["key"]]),
         "song": r["song"], "performer": r["performer"], "set": r["set"]}
        for r, duration in zip(chosen, durations)
        for start in window_starts(duration, args.window_seconds, args.windows_per_track)
    ]
    print(f"songs: {len(chosen)} of {len(selection)} recordings on disk, {len(items)} windows")
    return items


def hooktheory_items(args: argparse.Namespace) -> list[dict]:
    plan = args.data_root / "hooktheory" / "segments.jsonl"
    if not plan.exists():
        print(f"hooktheory: no {plan}, skipped")
        return []
    segments = [json.loads(line) for line in plan.read_text(encoding="utf-8").splitlines()]
    items = [
        {"id": s["id"], "start": 0.0, "path": str(args.data_root / s["audio"]),
         "video": s["video"], "artist": s["artist"], "song": s["song"], "mode": s["mode"]}
        for s in segments
        if (args.data_root / s["audio"]).exists()
    ]
    print(f"hooktheory: {len(items)} of {len(segments)} planned windows on disk")
    return items


# --------------------------------------------------------------------------
# Signal features
# --------------------------------------------------------------------------


def chroma_features(y: np.ndarray, sr: int, seconds: float) -> np.ndarray:
    chroma, times = beat_sync_chroma(y, sr)
    parts = describe_track(chroma, times, [0.0], seconds, PATCH_BEATS, min_beats=1)
    return np.concatenate([parts[name][0] for name in ("abs", "rel", "dftm")])


def timbre_features(y: np.ndarray, sr: int) -> np.ndarray:
    """Mean and standard deviation over the window of frame-level timbre features."""
    import librosa

    magnitude = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
    mel = librosa.feature.melspectrogram(S=magnitude**2, sr=sr)
    frames = np.concatenate([
        librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=20),
        librosa.feature.spectral_centroid(S=magnitude, sr=sr),
        librosa.feature.spectral_bandwidth(S=magnitude, sr=sr),
        librosa.feature.spectral_rolloff(S=magnitude, sr=sr),
        librosa.feature.spectral_flatness(S=magnitude),
    ])
    return np.concatenate([frames.mean(1), frames.std(1)]).astype(np.float32)


class ProbeWindows(Dataset):
    """Item -> waveform, chroma and timbre statistics; failures come back flagged."""

    def __init__(self, items: list[dict], config: WindowConfig) -> None:
        self.items = items
        self.config = config

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict | tuple[int, str]:
        item = self.items[index]
        try:
            wave = decode_window(Path(item["path"]), item["start"], self.config)
            y, sr = wave.numpy(), self.config.sample_rate
            if not np.abs(y).max() > 1e-4:
                raise ValueError("silent window")
            return {
                "index": index,
                "wave": wave,
                "chroma": torch.from_numpy(chroma_features(y, sr, self.config.window_seconds)),
                "timbre": torch.from_numpy(timbre_features(y, sr)),
            }
        except Exception as exc:  # noqa: BLE001 - one bad file must not stop the run
            stderr = getattr(exc, "stderr", b"") or b""
            return index, f"{item['path']}: {stderr.decode(errors='replace').strip() or exc!r}"


def collate(batch: list) -> tuple[dict | None, list[str]]:
    good = [b for b in batch if isinstance(b, dict)]
    errors = [b[1] for b in batch if not isinstance(b, dict)]
    if not good:
        return None, errors
    out = {k: torch.stack([b[k] for b in good]) for k in ("wave", "chroma", "timbre")}
    out["index"] = [b["index"] for b in good]
    return out, errors


# --------------------------------------------------------------------------
# Encoders
# --------------------------------------------------------------------------


class Representations:
    """Waveforms (B, L) -> {name: (B, dim) fp32}: MERT once, then every encoder."""

    def __init__(self, checkpoints: dict[str, Path], seed: int, device: torch.device) -> None:
        self.device = device
        self.models = {}
        configs = []
        for name, path in checkpoints.items():
            self.models[name], config = load_frozen_encoder(path, device)
            configs.append(config)
        if len({c.mert.model_name for c in configs}) > 1:
            raise SystemExit("the checkpoints use different MERT models")
        torch.manual_seed(seed)
        untrained = DisentanglementModel(configs[0])
        del untrained.decoder
        self.models["random"] = untrained.requires_grad_(False).eval().to(device)
        self.mert = MertExtractor(configs[0].mert).to(device)
        self.micro_batch = configs[0].mert.micro_batch
        self.autocast = (torch.autocast("cuda", dtype=torch.bfloat16)
                         if device.type == "cuda" else nullcontext())

    @torch.no_grad()
    def __call__(self, waves: torch.Tensor) -> dict[str, np.ndarray]:
        chunks = []
        for chunk in waves.to(self.device).split(self.micro_batch):
            out = {}
            with self.autocast:
                hidden = self.mert(chunk)
                for name, model in self.models.items():
                    mixes = model.mix(hidden)
                    tokens = model.encode_mixes(*mixes)
                    for branch, mix, z in zip(("content", "style"), mixes, tokens):
                        out[f"{name}/{branch}"] = z.flatten(1).float().cpu()
                        if name != "random":
                            pooled = mix.mean(dim=1, dtype=torch.float32)
                            out[f"{name}/{branch}_mix"] = pooled.cpu()
            chunks.append(out)
        return {k: torch.cat([c[k] for c in chunks]).numpy() for k in chunks[0]}


# --------------------------------------------------------------------------
# Cache
# --------------------------------------------------------------------------


def write_npz_shard(root: Path, index: int, arrays: dict[str, np.ndarray],
                    rows: list[dict]) -> None:
    """The .jsonl is renamed into place last: a shard without one does not count."""
    stem = root / f"shard_{index:05d}"
    tmp = stem.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, stem.with_suffix(".npz"))
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    os.replace(tmp, stem.with_suffix(".jsonl"))


def cache_set(root: Path, items: list[dict], encode: Representations,
              args: argparse.Namespace) -> None:
    shards = sorted(root.glob("shard_*.jsonl"))
    cached = {(r["id"], r["start"]) for path in shards
              for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
    todo = [i for i in items if (i["id"], i["start"]) not in cached]
    print(f"{root.name}: {len(cached)} windows cached, {len(todo)} to do")
    next_shard = 1 + max((int(p.stem.split("_")[1]) for p in shards), default=-1)
    config = WindowConfig(window_seconds=args.window_seconds)
    started, n_done, errors = time.time(), 0, []
    for offset in range(0, len(todo), args.shard_size):
        chunk = todo[offset : offset + args.shard_size]
        loader = DataLoader(ProbeWindows(chunk, config), batch_size=args.batch,
                            num_workers=args.num_workers, collate_fn=collate)
        parts: dict[str, list[np.ndarray]] = {}
        rows = []
        for batch, failed in loader:
            errors += failed
            if batch is None:
                continue
            arrays = encode(batch["wave"])
            arrays |= {k: batch[k].numpy() for k in ("chroma", "timbre")}
            for name, array in arrays.items():
                small = name not in ("chroma", "timbre")
                parts.setdefault(name, []).append(
                    array.astype(np.float16 if small else np.float32))
            rows += [{k: v for k, v in chunk[i].items() if k != "path"}
                     for i in batch["index"]]
        if not rows:
            raise SystemExit("every window of a shard failed:\n  " + "\n  ".join(errors[-3:]))
        write_npz_shard(root, next_shard, {k: np.concatenate(v) for k, v in parts.items()}, rows)
        next_shard += 1
        n_done += len(rows)
        rate = n_done / (time.time() - started)
        left = max(len(todo) - offset - len(chunk), 0) / rate / 60
        print(f"  {offset + len(chunk)}/{len(todo)}: {rate:.1f} windows/s, about "
              f"{left:.0f} min left, {len(errors)} failed")
    for line in errors[:5]:
        print(f"  failed: {line}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sets", nargs="+", choices=SETS, default=list(SETS))
    parser.add_argument("--window-seconds", type=float, default=20.0)
    parser.add_argument("--windows-per-track", type=int, default=4,
                        help="factory and songs sets")
    parser.add_argument("--min-performers", type=int, default=3, help="factory set")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=os.cpu_count() or 4)
    parser.add_argument("--shard-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0, help="of the untrained encoder")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)

    checkpoints = {path.parent.name: path for path in args.checkpoints}
    if len(checkpoints) < len(args.checkpoints) or "random" in checkpoints:
        raise SystemExit("the checkpoints' folder names must differ, and not be 'random'")

    planners = {"factory": factory_items, "songs": song_items,
                "hooktheory": hooktheory_items}
    items = {name: planners[name](args) for name in args.sets}
    items = {name: planned for name, planned in items.items() if planned}
    if not items:
        raise SystemExit("no windows: check --data-root")
    for name, planned in items.items():
        label = {"factory": "performer", "songs": "song", "hooktheory": "mode"}[name]
        print(f"  {name}: {dict(Counter(i[label] for i in planned))}")

    identity = {
        "checkpoints": {name: file_sha256(path) for name, path in checkpoints.items()},
        "window_seconds": args.window_seconds,
        "seed": args.seed,
    }
    encode = Representations(checkpoints, args.seed, pick_device(args.device))
    for name, planned in items.items():
        root = args.out / name
        extra = {}
        if name != "hooktheory":
            extra["windows_per_track"] = args.windows_per_track
        if name == "factory":
            extra["min_performers"] = args.min_performers
        open_cache_dir(root, identity | extra)
        cache_set(root, planned, encode, args)


if __name__ == "__main__":
    main()
