"""On-the-fly S-second window datasets over full downloaded tracks.

Windows are never materialized to disk: each __getitem__ seeks into the
source file with ffmpeg and decodes exactly one window at the MERT sample
rate. Aligned cover pairs map a random anchor point on the stored warping
path (data/alignments/) from cover A's timeline to cover B's.

Both datasets return raw waveforms; MERT runs inside the training loop
(phase-1 online feature strategy, see CLAUDE.md "Feature caching strategy").
"""

from __future__ import annotations

import random
import subprocess
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.augment import augment_waveform
from src.data.manifest import PairEntry, StylePairEntry, TrackEntry


@dataclass(frozen=True)
class WindowConfig:
    window_seconds: float = 20.0
    sample_rate: int = 24000  # MERT-v1-330M input rate
    # MIL-NCE hooks: number of candidate B-windows per aligned anchor and the
    # max jitter (seconds) of each extra candidate around the aligned point.
    n_candidates: int = 1
    candidate_spread_seconds: float = 4.0
    # Style-only augmentation of the pair's A-side window (AugmentConfig).
    # None = off. Only the A side is touched, so the B side stays a clean
    # reconstruction target; see src/data/augment.py.
    augment: object | None = None

    @property
    def window_samples(self) -> int:
        return round(self.window_seconds * self.sample_rate)


def decode_window(
    audio_path: Path, start_seconds: float, config: WindowConfig
) -> torch.Tensor:
    """Decode one window as mono float32 at config.sample_rate, exact length."""
    cmd = [
        "ffmpeg", "-v", "error",
        "-ss", f"{max(start_seconds, 0.0):.3f}",
        "-i", str(audio_path),
        "-t", f"{config.window_seconds:.3f}",
        "-f", "f32le", "-ac", "1", "-ar", str(config.sample_rate),
        "pipe:1",
    ]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    wave = np.frombuffer(out, dtype=np.float32).copy()
    n = config.window_samples
    if len(wave) < n:
        wave = np.pad(wave, (0, n - len(wave)))
    return torch.from_numpy(wave[:n])


def _clamped_start(center: float, duration: float, window: float) -> float:
    """Window start so the window is centered at `center` but stays in-bounds."""
    return min(max(center - window / 2.0, 0.0), max(duration - window, 0.0))


class TrackWindowDataset(Dataset):
    """One random window per track per epoch (plain-reconstruction stream)."""

    def __init__(
        self, tracks: list[TrackEntry], data_root: Path, config: WindowConfig
    ) -> None:
        self.tracks = [t for t in tracks if t.duration >= config.window_seconds]
        self.data_root = data_root
        self.config = config

    def __len__(self) -> int:
        return len(self.tracks)

    def __getitem__(self, index: int) -> dict:
        track = self.tracks[index]
        start = random.uniform(0.0, track.duration - self.config.window_seconds)
        wave = decode_window(self.data_root / track.audio, start, self.config)
        return {"wave": wave, "key": track.key, "start": start}


class AlignedPairDataset(Dataset):
    """Aligned cover-pair windows (contrastive + cover-swap streams).

    Each item picks a random anchor on the pair's warping path, maps it from
    A's timeline to B's, and decodes a window centered on each side. With
    config.n_candidates > 1, extra B-windows are decoded at jittered centers
    around the aligned point (MIL-NCE-style soft positives).
    """

    def __init__(
        self,
        pairs: list[PairEntry],
        tracks: list[TrackEntry],
        data_root: Path,
        config: WindowConfig,
    ) -> None:
        durations = {t.key: t.duration for t in tracks}
        paths = {t.key: t.audio for t in tracks}
        self.pairs = [
            p
            for p in pairs
            if durations.get(p.key_a, 0.0) >= config.window_seconds
            and durations.get(p.key_b, 0.0) >= config.window_seconds
        ]
        self.durations = durations
        self.audio_paths = paths
        self.data_root = data_root
        self.config = config

    def __len__(self) -> int:
        return len(self.pairs)

    def _anchor(self, pair: PairEntry) -> tuple[float, float]:
        """Sample an aligned (t_a, t_b) anchor, preferring in-bounds centers."""
        data = np.load(self.data_root / pair.alignment)
        t_a, t_b = data["t_a"], data["t_b"]
        half = self.config.window_seconds / 2.0
        dur_a = self.durations[pair.key_a]
        dur_b = self.durations[pair.key_b]
        valid = (
            (t_a >= half)
            & (t_a <= dur_a - half)
            & (t_b >= half)
            & (t_b <= dur_b - half)
        )
        indices = np.flatnonzero(valid)
        if len(indices) == 0:  # short tracks: fall back to the path midpoint
            index = len(t_a) // 2
        else:
            index = int(random.choice(indices))
        return float(t_a[index]), float(t_b[index])

    def __getitem__(self, index: int) -> dict:
        return self._cover_item(index)

    def _cover_item(self, index: int, swap: bool = False) -> dict:
        """The two aligned windows; swap=True exchanges the roles of A and B."""
        pair = self.pairs[index]
        config = self.config
        key_a, key_b = pair.key_a, pair.key_b
        anchor_a, anchor_b = self._anchor(pair)
        if swap:
            key_a, key_b = key_b, key_a
            anchor_a, anchor_b = anchor_b, anchor_a
        dur_a = self.durations[key_a]
        dur_b = self.durations[key_b]
        path_a = self.data_root / self.audio_paths[key_a]
        path_b = self.data_root / self.audio_paths[key_b]

        start_a = _clamped_start(anchor_a, dur_a, config.window_seconds)
        wave_a = decode_window(path_a, start_a, config)
        if config.augment is not None and config.augment.enabled:
            # A dedicated RNG, not the global one: augmentation must not shift
            # the window-sampling stream, or an augment-on run and an
            # augment-off run would see different windows and the ablation
            # would confound the two. torch.initial_seed() is set per worker
            # per epoch by the DataLoader, so this varies across epochs when
            # num_workers > 0 and is fixed per item when it is 0 (which is what
            # --overfit-batches wants).
            wave_a = augment_waveform(
                wave_a,
                config.sample_rate,
                config.augment,
                random.Random(torch.initial_seed() + index),
            )

        centers_b = [anchor_b] + [
            anchor_b + random.uniform(-1.0, 1.0) * config.candidate_spread_seconds
            for _ in range(config.n_candidates - 1)
        ]
        waves_b = torch.stack(
            [
                decode_window(
                    path_b, _clamped_start(c, dur_b, config.window_seconds), config
                )
                for c in centers_b
            ]
        )
        return {
            "wave_a": wave_a,
            "waves_b": waves_b,  # (n_candidates, window_samples)
            "key_a": key_a,
            "key_b": key_b,
            "start_a": start_a,
            "score": pair.score,
            "oti": pair.oti,
            "anchor_a": anchor_a,  # aligned window centers, seconds
            "anchor_b": anchor_b,
        }


class CoverStyleDataset(AlignedPairDataset):
    """A cover pair plus a same-album pair, sharing recording A when possible.

    Each item holds four windows:

        A, B   an aligned cover pair, as in AlignedPairDataset
        S, T   a style pair: one performer, two different works

    If either side of the cover pair has an album-mate, that side becomes A, S
    is A's own window *without* augmentation, and T is a random window of the
    mate. B is then a hard negative for the style loss (S's content, another
    style) and T one for the content loss (A's style, another content). Such an
    item is "linked". Otherwise S and T come from a random performer, drawn
    uniformly over performers so that prolific ones do not dominate.
    """

    def __init__(
        self,
        pairs: list[PairEntry],
        tracks: list[TrackEntry],
        data_root: Path,
        config: WindowConfig,
        style_pairs: list[StylePairEntry],
        performers: dict[str, int],
    ) -> None:
        super().__init__(pairs, tracks, data_root, config)
        self.performers = performers
        mates: dict[str, list[str]] = defaultdict(list)
        by_performer: dict[int, list[StylePairEntry]] = defaultdict(list)
        for pair in style_pairs:
            if min(
                self.durations.get(pair.key_a, 0.0), self.durations.get(pair.key_b, 0.0)
            ) < config.window_seconds:
                continue
            mates[pair.key_a].append(pair.key_b)
            mates[pair.key_b].append(pair.key_a)
            by_performer[pair.performer].append(pair)
        if not by_performer:
            raise ValueError("no usable style pairs")
        self.mates = dict(mates)
        self.by_performer = list(by_performer.values())
        self.n_linked = sum(
            p.key_a in self.mates or p.key_b in self.mates for p in self.pairs
        )

    def _random_start(self, key: str) -> float:
        return random.uniform(0.0, self.durations[key] - self.config.window_seconds)

    def __getitem__(self, index: int) -> dict:
        pair = self.pairs[index]
        a_linked, b_linked = pair.key_a in self.mates, pair.key_b in self.mates
        swap = b_linked and (not a_linked or random.random() < 0.5)
        item = self._cover_item(index, swap)
        linked = a_linked or b_linked
        if linked:
            key_s, start_s = item["key_a"], item["start_a"]
            key_t = random.choice(self.mates[key_s])
        else:
            style = random.choice(random.choice(self.by_performer))
            key_s, key_t = random.sample((style.key_a, style.key_b), 2)
            start_s = self._random_start(key_s)

        def window(key: str, start: float) -> torch.Tensor:
            return decode_window(
                self.data_root / self.audio_paths[key], start, self.config
            )

        item |= {
            "wave_s": window(key_s, start_s),
            "wave_t": window(key_t, self._random_start(key_t)),
            "key_s": key_s,
            "key_t": key_t,
            "performer_s": self.performers[key_s],
            "performer_b": self.performers[item["key_b"]],
            "linked": float(linked),
        }
        return item


class StyleEvalDataset(Dataset):
    """Held-out style pairs, one fixed (centred) window per recording."""

    def __init__(
        self,
        style_pairs: list[StylePairEntry],
        tracks: list[TrackEntry],
        data_root: Path,
        config: WindowConfig,
    ) -> None:
        self.tracks = {t.key: t for t in tracks if t.duration >= config.window_seconds}
        self.pairs = [
            p for p in style_pairs if p.key_a in self.tracks and p.key_b in self.tracks
        ]
        self.data_root = data_root
        self.config = config

    def __len__(self) -> int:
        return len(self.pairs)

    def _window(self, key: str) -> torch.Tensor:
        track = self.tracks[key]
        start = _clamped_start(
            track.duration / 2.0, track.duration, self.config.window_seconds
        )
        return decode_window(self.data_root / track.audio, start, self.config)

    def __getitem__(self, index: int) -> dict:
        pair = self.pairs[index]
        return {
            "wave_s": self._window(pair.key_a),
            "wave_t": self._window(pair.key_b),
            "key_s": pair.key_a,
            "key_t": pair.key_b,
            "performer": pair.performer,
        }
