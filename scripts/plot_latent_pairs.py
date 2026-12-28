#!/usr/bin/env python3
"""Compare the latent spaces of several encoders on two kinds of song groups.

  covers  groups of recordings of one composition by different performers
          (same content, different style), from an evaluation split. One "hub"
          recording is fixed at one 20 s window, and every other member's
          window is aligned to it with chroma correlation >= --min-corr. Two
          non-hub members are linked through the hub only: their own
          correlation is not checked.
  albums  groups of songs from one album by one performer (same style,
          different content). The performers are those build_style_manifest.py
          held out, so their pairs were never style positives. These are
          *training-split* recordings: they may have been in cover pairs, for
          every encoder compared here. test50 has 50 works, too few to
          hold several songs of one album.

Every window goes through every encoder. A song is the mean of its 8 tokens,
L2-normalised: the vector the contrastive losses and retrieval metrics use.

Figures, each a grid with one row per encoder and columns content | style:

  map_matched      2-D map; content tokens on covers, style tokens on albums.
                   Songs of one group should sit together.
  cosine_matched   the same songs, cosine similarity of the full 256-d vectors.
                   Bright blocks on the diagonal are what we want.
  map_leakage,     the other two cells: content tokens on albums, style tokens
  cosine_leakage   on covers. Here groups should NOT sit together.

The groups drawn are a seeded random draw, made without looking at any
embedding. The numbers under each cosine panel use every group, not only the
drawn ones:
  same / different   mean cosine of two songs of one group / of two groups
  AUROC              chance that a random same-group pair is closer than a
                     random different-group pair; 0.5 = no structure. Compare
                     encoders with this: it ignores the scale of the cosines,
                     which differs between encoders.

Writes the figures, summary.json, groups.json and embeddings.npz to --out.
--replot redraws from the saved embeddings, without GPU or audio.

These figures describe the encoders. Do not choose a checkpoint or a setting
from them: test50 is not a selection split.

Example:
    python scripts/plot_latent_pairs.py --data-root $DATA --audio-s3 $AUDIO_S3 \\
        --encoder mqa-w100=checkpoints/mqa-w100/best.pt \\
        --encoder d-strict70=checkpoints/d-strict70/best.pt
    python scripts/plot_latent_pairs.py --replot --method pca
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR.parent))

from shs100k_meta import DEFAULT_DATA_ROOT  # noqa: E402

SURFACE, INK, INK_2 = "#ffffff", "#191919", "#666666"
# Eight hues cannot all be told apart in a scatter, so every point also carries
# its group number; color is the secondary cue.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600",
          "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
DARK_TEXT = {"#f47230", "#00b894", "#f2a600", "#ee7fac"}
RAMP = LinearSegmentedColormap.from_list(
    "cosine",
    ["#f4f8fe", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95",
     "#0d366b"],
)
BRANCHES = ("content", "style")
SET_NAMES = {"covers": "covers: same content, different style",
             "albums": "one album: same style, different content"}


# --------------------------------------------------------------------------
# Choosing the songs
# --------------------------------------------------------------------------
# A group is {"label": str, "members": [{"key", "start", "name"}, ...]}.


def star_group(scored: list, args, meta: dict, rng: random.Random) -> list[dict]:
    """The largest set of recordings aligned to one window of one hub.

    scored: the Scored pairs of one work. Members are [hub, partner, ...], all
    by different performers, with the start of each window in seconds.
    """
    from filter_covers import same_performer

    half, tolerance = args.window_seconds / 2, 1.0
    partners: dict[str, dict[str, tuple]] = defaultdict(dict)
    for r in scored:
        accepted = r.accepted(args.min_corr, args.min_coverage)
        if accepted.sum() < args.min_anchors:
            continue
        t_a, t_b, corr = r.t_a[accepted], r.t_b[accepted], r.corr[accepted]
        partners[r.job.key_a][r.job.key_b] = (t_a, t_b, corr)
        order = np.argsort(t_b, kind="stable")
        partners[r.job.key_b][r.job.key_a] = (t_b[order], t_a[order], corr[order])

    best: list[dict] = []
    for hub in sorted(partners):
        stop = max(t[-1] for t, _, _ in partners[hub].values())
        grid = np.arange(half, stop + 1.0)
        nearest = {
            key: np.abs(t[None, :] - grid[:, None]).argmin(axis=1)
            for key, (t, _, _) in partners[hub].items()
        }
        counts = sum(
            (np.abs(partners[hub][key][0][index] - grid) <= tolerance).astype(int)
            for key, index in nearest.items()
        )
        g = int(np.argmax(counts))
        members = [{"key": hub, "start": float(grid[g] - half), "corr_to_hub": 1.0}]
        keys = sorted(nearest)
        rng.shuffle(keys)
        for key in keys:
            t_hub, t_partner, corr = partners[hub][key]
            i = nearest[key][g]
            if abs(t_hub[i] - grid[g]) > tolerance or any(
                same_performer(meta[key], meta[m["key"]]) for m in members
            ):
                continue
            # keep the residual offset, so both windows show the same passage
            start = float(t_partner[i] + grid[g] - t_hub[i] - half)
            members.append(
                {"key": key, "start": start, "corr_to_hub": float(corr[i])}
            )
        if len(members) > len(best):
            best = members
    return best[: args.songs_per_cover]


def cover_groups(args) -> tuple[list[dict], dict[str, str]]:
    from filter_covers import Job, same_performer, score_all, source_split
    from shs100k_meta import chroma_dir, split_tracks
    from src.data.manifest import read_tracks

    entries = read_tracks(args.data_root, args.cover_split)
    sources = sorted({source_split(t) for t in entries})
    meta = {t.key: t for s in sources for t in split_tracks(s)}
    chroma = {p.stem: p for s in sources
              for p in chroma_dir(args.data_root, s).glob("*.npz")}
    tracks = {t.key: t for t in entries if t.key in chroma and t.key in meta
              and t.duration >= args.window_seconds}
    if not tracks:
        raise SystemExit(
            f"no {args.cover_split} track has chroma under {args.data_root}/chroma; "
            f"restore chroma.tgz"
        )
    works: dict[int, list[str]] = defaultdict(list)
    for key in sorted(tracks):
        works[tracks[key].song_id].append(key)

    rng = random.Random(args.seed)
    jobs = []
    for work in sorted(works):
        keys = works[work]
        keys = rng.sample(keys, min(args.max_recordings, len(keys)))
        for a, b in combinations(keys, 2):
            if meta[a].youtube_id == meta[b].youtube_id or same_performer(meta[a], meta[b]):
                continue
            # alignment=None: aligned here, with align_covers.py's settings
            jobs.append(Job(a, b, str(chroma[a]), str(chroma[b]), None,
                            tracks[a].duration, tracks[b].duration,
                            args.window_seconds / 2, 0.2, 0.8, 0.5))
    print(f"[covers] aligning {len(jobs)} pairs over {len(works)} works")
    by_work = defaultdict(list)
    for r in score_all(jobs, args.workers, "covers"):
        duplicate = r.path_corr >= 0.97 and r.oti == 0 and abs(r.slope - 1) < 0.01
        if r.status == "ok" and not duplicate:
            by_work[tracks[r.job.key_a].song_id].append(r)

    groups = []
    for work in sorted(by_work):
        members = star_group(by_work[work], args, meta, rng)
        if len(members) < 2:
            continue
        for m in members:
            m["name"] = f"{meta[m['key']].artist} - {meta[m['key']].title}"
            limit = tracks[m["key"]].duration - args.window_seconds
            m["start"] = min(max(m["start"], 0.0), limit)
        title = Counter(meta[k].title for k in works[work]).most_common(1)[0][0]
        groups.append({"label": title, "members": members})
    return groups, {k: t.audio for k, t in tracks.items()}


def album_groups(args) -> tuple[list[dict], dict[str, str]]:
    from filter_covers import source_split
    from shs100k_meta import split_tracks
    from src.data.manifest import read_performers, read_style_pairs, read_tracks

    entries = read_tracks(args.data_root, args.style_manifest)
    tracks = {t.key: t for t in entries if t.duration >= args.window_seconds}
    meta = {t.key: t for s in sorted({source_split(t) for t in entries})
            for t in split_tracks(s)}
    performers = read_performers(args.data_root, args.style_manifest)
    held_out = {p.performer for p in
                read_style_pairs(args.data_root, args.style_manifest, held_out=True)}
    albums: dict[tuple[int, str], set[str]] = defaultdict(set)
    with open(args.artist_pairs, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            a, b = row["key_a"], row["key_b"]
            if row["relation"] != "same_album" or a not in tracks or b not in tracks:
                continue
            if performers[a] == performers[b] and performers[a] in held_out:
                albums[performers[a], row["album_a"]] |= {a, b}

    rng = random.Random(args.seed)
    largest: dict[int, dict] = {}  # one album per performer
    for (performer, album), keys in sorted(albums.items()):
        order = sorted(keys)
        rng.shuffle(order)
        members, seen_works, seen_videos = [], set(), set()
        for key in order:
            track = tracks[key]
            if track.song_id in seen_works or meta[key].youtube_id in seen_videos:
                continue
            seen_works.add(track.song_id)
            seen_videos.add(meta[key].youtube_id)
            members.append({
                "key": key,
                "start": (track.duration - args.window_seconds) / 2,  # as in validation
                "name": f"{meta[key].artist} - {meta[key].title}",
            })
        members = members[: args.songs_per_album]
        if len(members) >= 2 and len(members) > len(
            largest.get(performer, {"members": []})["members"]
        ):
            artist = meta[members[0]["key"]].artist
            largest[performer] = {"label": f"{artist}: {album}", "members": members}
    return [largest[p] for p in sorted(largest)], {k: t.audio for k, t in tracks.items()}


def choose_drawn(groups: list[dict], n_groups: int, n_songs: int, seed: int) -> list[int]:
    """Indices of the groups to draw: random among full ones, then the largest."""
    order = list(range(len(groups)))
    random.Random(seed).shuffle(order)
    order.sort(key=lambda i: -min(len(groups[i]["members"]), n_songs))  # stable
    return sorted(order[:n_groups])


# --------------------------------------------------------------------------
# Embedding
# --------------------------------------------------------------------------


def embed(windows: list[tuple[Path, float]], encoders: dict[str, Path], args) -> dict:
    """{(encoder, branch): (n_windows, 256)}, every encoder on the same windows."""
    import torch

    from src.config import config_from_dict
    from src.data.windows import WindowConfig, decode_window
    from src.losses import pool_tokens
    from src.models import DisentanglementModel, MertExtractor
    from src.training import pick_device

    device = pick_device(args.device)
    models, mert, mert_config = {}, None, None
    for name, path in encoders.items():
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        config = config_from_dict(checkpoint["config"])
        model = DisentanglementModel(config)
        model.load_state_dict(checkpoint["model"])
        models[name] = model.to(device).eval()
        print(f"[{name}] {path}, step {checkpoint['step']}")
        if mert is None:
            mert, mert_config = MertExtractor(config.mert).to(device), config.mert
        elif config.mert.model_name != mert_config.model_name:
            raise SystemExit("the encoders were trained on different MERT models")

    window_config = WindowConfig(window_seconds=args.window_seconds)
    out = defaultdict(list)
    with torch.no_grad():
        for i in range(0, len(windows), args.batch):
            waves = torch.stack([decode_window(path, start, window_config)
                                 for path, start in windows[i : i + args.batch]])
            hidden = mert(waves.to(device))
            for name, model in models.items():
                tokens = model.encode_mixes(*model.mix(hidden))
                for branch, value in zip(BRANCHES, tokens):
                    out[name, branch].append(pool_tokens(value).float().cpu().numpy())
            if (i // args.batch) % 20 == 0:
                print(f"[embed] {min(i + args.batch, len(windows))}/{len(windows)}")
    return {k: np.concatenate(v) for k, v in out.items()}


# --------------------------------------------------------------------------
# Numbers
# --------------------------------------------------------------------------


def pair_statistics(vectors: np.ndarray, groups: np.ndarray) -> dict:
    """Cosine of same-group against different-group pairs, over all songs."""
    i, j = np.triu_indices(len(vectors), 1)
    cosine = (vectors @ vectors.T)[i, j]
    same = groups[i] == groups[j]
    ranks = np.empty(len(cosine))
    ranks[np.argsort(cosine)] = np.arange(1, len(cosine) + 1)
    n_same, n_different = int(same.sum()), int((~same).sum())
    auroc = (ranks[same].sum() - n_same * (n_same + 1) / 2) / (n_same * n_different)
    return {
        "same": float(cosine[same].mean()),
        "different": float(cosine[~same].mean()),
        "different_sd": float(cosine[~same].std()),
        "auroc": float(auroc),
        "songs": len(vectors),
        "groups": len(np.unique(groups)),
        "same_pairs": n_same,
    }


def project(vectors: np.ndarray, method: str, perplexity: float, seed: int):
    """(n, 2) coordinates and a note on how to read them."""
    if method == "pca":
        centered = vectors - vectors.mean(axis=0)
        u, s, _ = np.linalg.svd(centered, full_matrices=False)
        return u[:, :2] * s[:2], f"{(s[:2] ** 2).sum() / (s ** 2).sum():.0%} of variance"
    from sklearn.manifold import TSNE

    perplexity = min(perplexity, (len(vectors) - 1) / 3)
    xy = TSNE(n_components=2, metric="cosine", init="pca", perplexity=perplexity,
              random_state=seed).fit_transform(vectors)
    return xy, "t-SNE: only neighbours mean anything"


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------


def text_on(color: str) -> str:
    return INK if color in DARK_TEXT else SURFACE


def group_key(fig, x: float, title: str, labels: list[str]) -> None:
    """The numbered legend of one column, below the panels."""
    fig.text(x, 0.185, title, fontsize=10, color=INK, weight="bold")
    for n, label in enumerate(labels):
        y = 0.163 - 0.019 * n
        color = COLORS[n % len(COLORS)]
        fig.text(x + 0.008, y, str(n + 1), fontsize=8, color=text_on(color),
                 ha="center", va="center",
                 bbox=dict(boxstyle="circle,pad=0.25", fc=color, ec="none"))
        label = label if len(label) <= 58 else label[:57] + "…"
        fig.text(x + 0.026, y, label, fontsize=9, color=INK_2, va="center",
                 parse_math=False)


def draw(kind: str, cells: str, data: dict, encoders: list[str], args) -> Path:
    """One figure: rows = encoders, columns = content tokens | style tokens."""
    columns = (("content", "covers"), ("style", "albums"))
    if cells == "leakage":
        columns = (("content", "albums"), ("style", "covers"))
    fig, axes = plt.subplots(
        len(encoders), 2, figsize=(12.5, 5.6 * len(encoders) + 2.6), squeeze=False,
        facecolor=SURFACE,
    )
    fig.subplots_adjust(left=0.07, right=0.94, top=0.90, bottom=0.25,
                        hspace=0.28, wspace=0.16)
    goal = ("songs of one group should be close" if cells == "matched"
            else "leakage: songs of one group should NOT be close")
    fig.suptitle(f"{'2-D map' if kind == 'map' else 'Cosine similarity'}, "
                 f"{cells} cells. {goal}", fontsize=14, color=INK, x=0.07, ha="left")
    image = None
    for col, (branch, set_name) in enumerate(columns):
        song_set = data[set_name]
        shown = song_set["shown"]  # song indices, ordered by drawn group
        number = song_set["number"]  # 0-based drawn-group number of each
        for row, name in enumerate(encoders):
            ax = axes[row, col]
            ax.set_facecolor(SURFACE)
            all_vectors = song_set["vectors"][name, branch]
            vectors, stats = all_vectors[shown], song_set["stats"][name, branch]
            ax.set_title(f"{name}, {branch} tokens\n{SET_NAMES[set_name]}",
                         fontsize=11, color=INK, loc="left")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#dddddd")
            if kind == "map":
                xy, note = project(vectors, args.method, args.perplexity, args.seed)
                for (x, y), n in zip(xy, number):
                    color = COLORS[n % len(COLORS)]
                    ax.scatter(x, y, s=170, color=color, edgecolor=SURFACE, linewidth=1.5)
                    ax.annotate(str(n + 1), (x, y), ha="center", va="center",
                                fontsize=8, color=text_on(color))
                ax.margins(0.08)
                ax.set_xlabel(note, fontsize=9, color=INK_2, loc="left")
                continue
            vmin = args.vmin
            image = ax.imshow(vectors @ vectors.T, cmap=RAMP, vmin=vmin, vmax=1.0,
                              interpolation="nearest")
            edges = np.flatnonzero(np.diff(number)) + 0.5
            for edge in edges:
                ax.axhline(edge, color=SURFACE, linewidth=1.5)
                ax.axvline(edge, color=SURFACE, linewidth=1.5)
            centers = [np.flatnonzero(number == n).mean() for n in np.unique(number)]
            names = [str(n + 1) for n in np.unique(number)]
            ax.set_xticks(centers, names, fontsize=9, color=INK_2)
            ax.set_yticks(centers, names, fontsize=9, color=INK_2)
            ax.tick_params(length=0)
            ax.set_xlabel(
                f"same {stats['same']:.2f}, different {stats['different']:.2f}, "
                f"AUROC {stats['auroc']:.3f}  (all {stats['groups']} groups, "
                f"{stats['songs']} songs)", fontsize=9, color=INK, loc="left")
        group_key(fig, 0.07 + 0.46 * col, SET_NAMES[set_name], song_set["labels"])
    if image is not None:
        bar = fig.colorbar(image, cax=fig.add_axes([0.955, 0.40, 0.012, 0.35]),
                           extend="min")
        bar.set_label("cosine similarity", color=INK_2, fontsize=9)
        bar.outline.set_visible(False)
    suffix = f"_{args.method}" if kind == "map" else ""
    path = args.out / f"{kind}_{cells}{suffix}.png"
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--encoder", action="append", default=[], metavar="NAME=CKPT",
                        help="repeat once per encoder; rows follow this order")
    parser.add_argument("--out", type=Path, default=Path("latent_pairs"))
    parser.add_argument("--replot", action="store_true",
                        help="redraw from --out/embeddings.npz")
    # songs
    parser.add_argument("--cover-split", default="test50")
    parser.add_argument("--style-manifest", default="train_w100_strict")
    parser.add_argument("--artist-pairs", type=Path,
                        default=DEFAULT_DATA_ROOT / "artist_pairs" / "train.jsonl")
    parser.add_argument("--groups", type=int, default=8, help="groups drawn, at most 8")
    parser.add_argument("--songs-per-cover", type=int, default=6)
    parser.add_argument("--songs-per-album", type=int, default=4)
    parser.add_argument("--max-recordings", type=int, default=24,
                        help="recordings per work considered; pairs grow as its square")
    parser.add_argument("--min-corr", type=float, default=0.7)
    parser.add_argument("--min-coverage", type=float, default=0.8)
    parser.add_argument("--min-anchors", type=int, default=8)
    parser.add_argument("--window-seconds", type=float, default=20.0)
    # running
    parser.add_argument("--audio-s3", default=None,
                        help="s3://BUCKET/PREFIX holding {split}/ audio, for missing tracks")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    # drawing
    parser.add_argument("--method", choices=("tsne", "pca"), default="tsne")
    parser.add_argument("--perplexity", type=float, default=6.0)
    parser.add_argument("--vmin", type=float, default=0.0,
                        help="cosine at the light end of the scale, shared by all panels")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    if not 2 <= args.groups <= len(COLORS):
        raise SystemExit(f"--groups must be between 2 and {len(COLORS)}")
    args.out.mkdir(parents=True, exist_ok=True)

    if args.replot:
        with open(args.out / "groups.json", encoding="utf-8") as f:
            saved = json.load(f)
        encoders, groups = saved["encoders"], saved["groups"]
    else:
        from listen_pairs import AudioSource

        if not args.encoder or any("=" not in e for e in args.encoder):
            raise SystemExit("pass --encoder NAME=CHECKPOINT at least once")
        checkpoints = {n: Path(p) for n, p in (e.split("=", 1) for e in args.encoder)}
        for path in checkpoints.values():
            if not path.exists():
                raise SystemExit(f"no checkpoint at {path}")
        encoders = list(checkpoints)
        # albums first: it is quick, so a missing file shows before the alignment
        albums, album_audio = album_groups(args)
        covers, cover_audio = cover_groups(args)
        groups = {"covers": covers, "albums": albums}
        for set_name, found in groups.items():
            sizes = Counter(len(g["members"]) for g in found)
            print(f"[{set_name}] {len(found)} groups; size: count {sorted(sizes.items())}")
            if len(found) < 2:
                raise SystemExit(f"too few {set_name} groups to compare")
        audio = AudioSource(args.data_root, cover_audio | album_audio, args.audio_s3,
                            args.out / "audio")
        windows = [(audio.path(m["key"]), m["start"])
                   for s in ("covers", "albums") for g in groups[s] for m in g["members"]]
        vectors = embed(windows, checkpoints, args)
        np.savez(args.out / "embeddings.npz",
                 **{f"{name}|{branch}": v for (name, branch), v in vectors.items()})
        with open(args.out / "groups.json", "w", encoding="utf-8") as f:
            json.dump({"encoders": encoders, "groups": groups,
                       "checkpoints": {n: str(p) for n, p in checkpoints.items()},
                       "cover_split": args.cover_split, "min_corr": args.min_corr},
                      f, indent=1, ensure_ascii=False)

    with np.load(args.out / "embeddings.npz") as stored:
        vectors = {tuple(k.rsplit("|", 1)): stored[k] for k in stored.files}

    data, offset = {}, 0
    for set_name in ("covers", "albums"):
        found = groups[set_name]
        group_of = np.array([i for i, g in enumerate(found) for _ in g["members"]])
        part = {k: v[offset : offset + len(group_of)] for k, v in vectors.items()}
        offset += len(group_of)
        per_group = args.songs_per_cover if set_name == "covers" else args.songs_per_album
        drawn = choose_drawn(found, args.groups, per_group, args.seed)
        shown = [np.flatnonzero(group_of == i)[:per_group] for i in drawn]
        data[set_name] = {
            "vectors": part,
            "stats": {k: pair_statistics(v, group_of) for k, v in part.items()},
            "shown": np.concatenate(shown),
            "number": np.repeat(np.arange(len(drawn)), [len(s) for s in shown]),
            "labels": [found[i]["label"] for i in drawn],
        }

    print(f"\n{'encoder':14s} {'tokens':8s} {'songs':7s} {'want':>5s} "
          f"{'same':>6s} {'diff.':>6s} {'AUROC':>6s}")
    summary = []
    for name in encoders:
        for branch in BRANCHES:
            for set_name in ("covers", "albums"):
                s = data[set_name]["stats"][name, branch]
                matched = (branch, set_name) in (("content", "covers"), ("style", "albums"))
                summary.append({"encoder": name, "tokens": branch, "set": set_name, **s})
                print(f"{name:14s} {branch:8s} {set_name:7s} "
                      f"{'high' if matched else 'low':>5s} {s['same']:6.3f} "
                      f"{s['different']:6.3f} {s['auroc']:6.3f}")
    with open(args.out / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    for cells in ("matched", "leakage"):
        for kind in ("map", "cosine"):
            print(f"wrote {draw(kind, cells, data, encoders, args)}")


if __name__ == "__main__":
    main()
