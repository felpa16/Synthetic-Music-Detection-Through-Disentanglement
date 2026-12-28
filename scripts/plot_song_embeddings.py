#!/usr/bin/env python3
"""2-D maps of human and synthetic songs in the spaces the detection flows read.

One point per song: test50 human songs in one color, each MoM generator in its
own color and marker. One figure per space:

    {encoder} content    the 8 content tokens of an --encoder
    {encoder} style      its 8 style tokens
    MERT-only            the MERT layer mix of --mert-flow, mean over time

The songs and windows are the ones evaluate_mom.py scores with the same --seed,
--per-source and --windows-per-song. A song is the average of its windows.

How a map is made:
  1. every dimension is standardized with the *human* songs' mean and std;
  2. --method tsne: PCA to 50 dimensions, then t-SNE. It shows which songs are
     neighbours. Distances between clusters, their sizes and the axes mean
     nothing, and one of its clusters is no proof of a cluster.
     --method pca: the two directions of largest variance over all the songs
     drawn. Distances are meaningful, but only within those two directions.

The generators' labels are not used by either method. Separation in a map is not
a detection result, nor is overlap a failure: two dimensions out of 1,024 or
2,048 are shown. The ROC curves (plot_roc.py) measure detection.

--tokens all8 (default) keeps the 8 tokens side by side, 2,048-d, which is what
the flows read. --tokens mean averages them, 256-d, which is what the
contrastive losses train and what plot_latent_pairs.py draws.

One MERT pass covers every space. Its result is saved in --out, so --replot
changes the method or the tokens without GPU or audio:

    embeddings.npz, songs.json, song_map_{space}_{method}_{tokens}.png, and
    song_map_all_{method}_{tokens}.png with every space in one grid

Example:
    python scripts/plot_song_embeddings.py --data-root $DATA --bucket $BUCKET \\
        --encoder mqa-w100=checkpoints/mqa-w100/best.pt \\
        --encoder dual-contrastive=checkpoints/d-strict70/best.pt \\
        --mert-flow checkpoints/mert-flow-unfrozen/mert_flow_last.pt \\
        --out figures/song-embeddings
    python scripts/plot_song_embeddings.py --out figures/song-embeddings --replot --method pca
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR.parent))

import evaluate_mom as em  # noqa: E402
from plot_flow_map import EXTRA_STYLE, GENERATOR_STYLE  # noqa: E402
from shs100k_meta import DEFAULT_DATA_ROOT  # noqa: E402

MERT_SPACE = "MERT-only"
PCA_DIMS = 50  # before t-SNE


# --------------------------------------------------------------------------
# Embedding (GPU)
# --------------------------------------------------------------------------


def embed(args: argparse.Namespace) -> None:
    """Song vectors of every space -> embeddings.npz, (n_songs, n_tokens, dim) each."""
    from contextlib import nullcontext

    import torch

    from src.data.windows import WindowConfig
    from src.models import MertExtractor
    from src.training import pick_device
    from track_mom import song_loader
    from train_flow import load_frozen_encoder

    device = pick_device(args.device)
    encoders, configs = {}, {}
    for name, path in args.encoders.items():
        encoders[name], configs[name] = load_frozen_encoder(path, device)
    mert_flow = None
    if args.mert_flow:
        from train_mert_flow import load_mert_flow

        mert_flow, configs[MERT_SPACE], checkpoint = load_mert_flow(args.mert_flow, device)
        if checkpoint.get("codec"):
            raise SystemExit(f"{args.mert_flow} was trained through a codec; this script "
                             "decodes the original audio")
    first = next(iter(configs.values()))
    for name, config in configs.items():
        if (config.mert.model_name, float(config.data.window_seconds)) != (
            first.mert.model_name, float(first.data.window_seconds)
        ):
            raise SystemExit(f"{name} uses another MERT model or window length")
    mert = MertExtractor(first.mert).to(device)
    autocast = (torch.autocast("cuda", dtype=torch.bfloat16)
                if device.type == "cuda" else nullcontext())

    window_seconds = float(first.data.window_seconds)
    s3 = None
    if args.mom_root is None or args.human_audio_key:
        from src.s3 import S3

        s3 = S3(args.bucket, args.region)
    groups = [em.human_songs(args.data_root, args.human_split, window_seconds)]
    for generator in args.generators:
        _, songs = (em.mom_songs_local(args.mom_root, generator) if args.mom_root
                    else em.mom_songs_s3(s3, args.mom_prefix, generator))
        groups.append(songs)
    groups = [em.deterministic_sample(g, args.per_source, args.seed) for g in groups]
    opener = em.AudioOpener(args.data_root, s3, args.human_audio_key,
                            args.mom_root is not None, None)
    if not args.human_audio_key:
        missing = [s for s in groups[0] if not opener.local_path(s).exists()]
        if missing:
            raise SystemExit(f"{len(missing)} of {len(groups[0])} human tracks are not under "
                             "--data-root; pass --human-audio-key to stream them")
    todo = em.interleave(groups)
    load = song_loader(
        opener, WindowConfig(window_seconds=window_seconds, sample_rate=first.mert.sample_rate),
        args.windows_per_song,
    )
    print(f"{len(todo)} songs, {args.windows_per_song} windows of {window_seconds:g} s each")

    vectors: dict[str, list[np.ndarray]] = {}
    songs, failures = [], []
    with torch.no_grad():
        for i, loaded in enumerate(em.prefetch(load, todo, args.fetch_workers), 1):
            where = f"{loaded.song.source}/{loaded.song.song_id}"
            if loaded.error is not None or not loaded.waves:
                failures.append(f"{where}: {loaded.error or 'shorter than one window'}")
                continue
            windows: dict[str, list] = {}
            for chunk in torch.stack(loaded.waves).to(device).split(first.mert.micro_batch):
                with autocast:
                    hidden = mert(chunk)
                    for name, model in encoders.items():
                        content, style = model.encode_mixes(*model.mix(hidden))
                        windows.setdefault(f"{name} content", []).append(content.float())
                        windows.setdefault(f"{name} style", []).append(style.float())
                if mert_flow is not None:
                    pooled = hidden.mean(dim=2, dtype=torch.float32)
                    windows.setdefault(MERT_SPACE, []).append(mert_flow.features(pooled)[:, None])
            for space, parts in windows.items():
                vectors.setdefault(space, []).append(torch.cat(parts).mean(dim=0).cpu().numpy())
            songs.append({"source": loaded.song.source, "song": loaded.song.song_id})
            if i % 100 == 0:
                print(f"  {i}/{len(todo)} songs")
    for line in failures[:10]:
        print(f"  failed: {line}")
    print(f"{len(songs)} songs embedded, {len(failures)} failed")
    if not songs:
        raise SystemExit("no song could be loaded")
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / "embeddings.npz", **{k: np.stack(v) for k, v in vectors.items()})
    with open(args.out / "songs.json", "w", encoding="utf-8") as f:
        json.dump({
            "human_split": args.human_split, "windows_per_song": args.windows_per_song,
            "seed": args.seed, "encoders": {n: str(p) for n, p in args.encoders.items()},
            "mert_flow": str(args.mert_flow) if args.mert_flow else None,
            "songs": songs,
        }, f, indent=1)


# --------------------------------------------------------------------------
# Projection
# --------------------------------------------------------------------------


def flatten(tokens: np.ndarray, how: str) -> np.ndarray:
    """(n, n_tokens, dim) -> (n, F)."""
    return tokens.mean(axis=1) if how == "mean" else tokens.reshape(len(tokens), -1)


def project(x: np.ndarray, human: np.ndarray, args: argparse.Namespace) -> tuple[np.ndarray, str]:
    """(n, 2) coordinates, and a note on what the axes are."""
    x = x.astype(np.float64)
    x = (x - x[human].mean(axis=0)) / np.maximum(x[human].std(axis=0), 1e-6)
    u, s, _ = np.linalg.svd(x - x.mean(axis=0), full_matrices=False)
    if args.method == "pca":
        share = s[:2] ** 2 / (s**2).sum()
        return u[:, :2] * s[:2], f"PCA: {share[0]:.0%} and {share[1]:.0%} of the variance"
    from sklearn.manifold import TSNE

    xy = TSNE(n_components=2, init="pca", perplexity=args.perplexity,
              random_state=args.seed).fit_transform(u[:, :PCA_DIMS] * s[:PCA_DIMS])
    return xy, "t-SNE: only neighbourhoods carry meaning"


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------


def draw(ax, xy: np.ndarray, sources: np.ndarray, order: list[str], title: str, note: str,
         seed: int) -> list:
    """Scatter in one panel; returns the legend handles."""
    from matplotlib.lines import Line2D

    ax.set_facecolor(em.SURFACE)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(em.GRID)
    ax.set_title(title, color=em.INK, fontsize=12, loc="left")
    ax.set_xlabel(note, color=em.INK_2, fontsize=9, loc="left")
    extra = [s for s in order if s != em.HUMAN and s not in GENERATOR_STYLE]
    styles = {
        s: (em.HUMAN_COLOR, "o") if s == em.HUMAN
        else GENERATOR_STYLE.get(s) or EXTRA_STYLE[extra.index(s) % len(EXTRA_STYLE)]
        for s in order
    }
    # in shuffled slices, so that no source is painted over all the others
    for part in np.array_split(np.random.default_rng(seed).permutation(len(xy)), 20):
        for source in order:
            index = part[sources[part] == source]
            color, marker = styles[source]
            ax.scatter(xy[index, 0], xy[index, 1], s=26, color=color, marker=marker,
                       alpha=0.85, edgecolors=em.SURFACE, linewidths=0.5)
    ax.margins(0.04)
    return [
        Line2D([], [], linestyle="none", marker=styles[s][1], markersize=8,
               markerfacecolor=styles[s][0], markeredgecolor=em.SURFACE,
               label=f"{s} ({int((sources == s).sum())})")
        for s in order
    ]


def report(args: argparse.Namespace) -> None:
    path = args.out / "embeddings.npz"
    if not path.exists():
        raise SystemExit(f"no {path}; run without --replot first")
    with open(args.out / "songs.json", encoding="utf-8") as f:
        saved = json.load(f)
    sources = np.array([s["source"] for s in saved["songs"]])
    present = set(sources.tolist())
    order = [s for s in (em.HUMAN, *em.GENERATORS) if s in present]
    order += sorted(present - set(order))
    if em.HUMAN not in present:
        raise SystemExit("no human songs were embedded")
    with np.load(path) as stored:
        spaces = {k: stored[k] for k in stored.files}

    suffix = f"{args.method}_{args.tokens}"
    subtitle = (f"human = {saved['human_split']} · one point per song, the average of its "
                f"{saved['windows_per_song']} windows")
    drawn = []
    for name, tokens in spaces.items():
        print(f"projecting {name}")
        xy, note = project(flatten(tokens, args.tokens), sources == em.HUMAN, args)
        title = name if name == MERT_SPACE else f"{name} tokens"
        drawn.append((title, xy, note))
        fig, ax = plt.subplots(figsize=(7.4, 7.6), facecolor=em.SURFACE)
        fig.subplots_adjust(left=0.03, right=0.97, top=0.91, bottom=0.12)
        handles = draw(ax, xy, sources, order, title, note, args.seed)
        fig.text(0.03, 0.965, subtitle, color=em.INK_2, fontsize=9)
        fig.legend(handles=handles, loc="lower center", ncol=len(order), frameon=False,
                   fontsize=9.5, labelcolor=em.INK, handletextpad=0.2, columnspacing=1.2)
        slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
        out = args.out / f"song_map_{slug}_{suffix}.png"
        fig.savefig(out, dpi=args.dpi, facecolor=em.SURFACE)
        plt.close(fig)
        print(f"wrote {out}")

    columns = 2
    rows = -(-len(drawn) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(12.5, 5.9 * rows + 1.2), squeeze=False,
                             facecolor=em.SURFACE)
    for ax, (title, xy, note) in zip(axes.flat, drawn):
        handles = draw(ax, xy, sources, order, title, note, args.seed)
    for ax in list(axes.flat)[len(drawn):]:
        ax.set_visible(False)
    fig.legend(handles=handles, loc="lower center", ncol=len(order), frameon=False, fontsize=11,
               labelcolor=em.INK)
    fig.text(0.02, 1 - 0.3 / fig.get_figheight(), subtitle, color=em.INK_2, fontsize=10)
    fig.tight_layout(rect=(0.01, 0.6 / fig.get_figheight(), 0.99, 1 - 0.5 / fig.get_figheight()))
    out = args.out / f"song_map_all_{suffix}.png"
    fig.savefig(out, dpi=args.dpi, facecolor=em.SURFACE)
    plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--encoder", action="append", default=[], metavar="NAME=CKPT",
                        help="a train.py checkpoint; repeat once per encoder")
    parser.add_argument("--mert-flow", type=Path, help="train_mert_flow.py checkpoint")
    parser.add_argument("--out", type=Path, default=Path("figures/song-embeddings"))
    parser.add_argument("--replot", action="store_true", help="redraw from --out/embeddings.npz")
    # songs
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--human-split", default="test50")
    parser.add_argument("--human-audio-key", default=None,
                        help="S3 key template for human tracks not on disk, as evaluate_mom.py")
    parser.add_argument("--bucket", default="songs-and-mert-features")
    parser.add_argument("--region", default=None)
    parser.add_argument("--mom-prefix", default="mom")
    parser.add_argument("--mom-root", type=Path, default=None,
                        help="read MoM from this local directory instead of S3")
    parser.add_argument("--generators", nargs="+", default=list(em.GENERATORS))
    parser.add_argument("--per-source", type=int, default=300)
    parser.add_argument("--windows-per-song", type=int, default=4)
    parser.add_argument("--fetch-workers", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    # drawing
    parser.add_argument("--method", choices=("tsne", "pca"), default="tsne")
    parser.add_argument("--tokens", choices=("all8", "mean"), default="all8")
    parser.add_argument("--perplexity", type=float, default=30.0)
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    if not args.replot:
        if any("=" not in e for e in args.encoder) or not (args.encoder or args.mert_flow):
            parser.error("pass --encoder NAME=CHECKPOINT and/or --mert-flow, or --replot")
        args.encoders = {n: Path(p) for n, p in (e.split("=", 1) for e in args.encoder)}
        for path in [*args.encoders.values(), *([args.mert_flow] if args.mert_flow else [])]:
            if not path.exists():
                raise SystemExit(f"no checkpoint at {path}")
        embed(args)
    report(args)


if __name__ == "__main__":
    main()
