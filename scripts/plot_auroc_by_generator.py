#!/usr/bin/env python3
"""AUROC of each detection flow against each generator, with 95 % intervals.

One dot per detector and generator, plus all generators pooled. AUROC is the
chance that a random human song scores higher than a random synthetic one:
1 = perfectly separated, 0.5 = chance, below 0.5 = the synthetic songs look more
human than human music.

Each --detector is an evaluate_mom.py --out-dir (scores.jsonl and run.json), as
in plot_roc.py. No GPU and no audio. Songs that some detector did not score are
left out of all of them.

Intervals: percentile bootstrap. Human songs are resampled by *work*, because
the songs of one work are not independent, and synthetic songs by song within
their generator. Every detector sees the same resamples, so the printed
*differences* between detectors are paired. Use those to compare two detectors:
two intervals can overlap in the figure while the paired difference excludes 0.
The intervals cover the choice of songs, not a second training run.

Writes auroc_by_generator.png and auroc_by_generator.json to --out.

Example:
    python scripts/plot_auroc_by_generator.py --aggregate mean --out figures/auroc \\
        --detector "content + style (mqa-w100)=checkpoints/flow-mqa-w100/mom_eval" \\
        --detector "MERT-only=checkpoints/mert-flow-unfrozen/mom_eval"
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import evaluate_mom as em  # noqa: E402
from plot_roc import load_shared  # noqa: E402
from plot_training_curves import SERIES  # noqa: E402

MARKERS = ("o", "s", "D", "^")  # a second cue beside color
ALL = "all generators"


def aurocs(scores: dict[str, np.ndarray], picks: dict[str, np.ndarray],
           generators: list[str]) -> list[float]:
    """AUROC per generator, then pooled, on the picked songs of each source."""
    human = scores[em.HUMAN][picks[em.HUMAN]]
    synthetic = [scores[g][picks[g]] for g in generators]
    return [em.auroc(human, s) for s in (*synthetic, np.concatenate(synthetic))]


def bootstrap(scores: dict[str, dict[str, np.ndarray]], works: np.ndarray,
              generators: list[str], reps: int, seed: int) -> dict[str, np.ndarray]:
    """{detector: (reps, n_generators + 1)}, the same resampled songs for every detector."""
    members = [np.flatnonzero(works == w) for w in np.unique(works)]
    sizes = {g: len(next(iter(scores.values()))[g]) for g in generators}
    rng = np.random.default_rng(seed)
    out: dict[str, list] = {name: [] for name in scores}
    for _ in range(reps):
        picks = {g: rng.integers(0, n, n) for g, n in sizes.items()}
        picks[em.HUMAN] = np.concatenate(
            [members[k] for k in rng.integers(0, len(members), len(members))]
        )
        for name in scores:
            out[name].append(aurocs(scores[name], picks, generators))
    return {name: np.array(v) for name, v in out.items()}


def interval(draws: np.ndarray) -> list[float]:
    return [float(q) for q in np.percentile(draws, [2.5, 97.5])]


def plot(results: dict[str, dict[str, dict]], groups: list[str], subtitle: str, out: Path,
         dpi: int) -> None:
    names = list(results)
    step = 0.8 / len(names)
    height = 1.9 + len(groups) * (0.3 + 0.3 * len(names))
    fig, ax = plt.subplots(figsize=(9.2, height), facecolor=em.SURFACE)
    ax.set_facecolor(em.SURFACE)
    lowest = min(e["ci95"][0] for r in results.values() for e in r.values())
    for i, (name, color, marker) in enumerate(zip(names, SERIES, MARKERS)):
        for row, group in enumerate(groups):
            entry = results[name][group]
            y = row + (i - (len(names) - 1) / 2) * step
            low, high = entry["ci95"]
            ax.plot([low, high], [y, y], color=color, linewidth=2, solid_capstyle="round")
            ax.plot(entry["auroc"], y, marker=marker, color=color, markersize=9, linestyle="none",
                    markeredgecolor=em.SURFACE, markeredgewidth=1.2,
                    label=name if row == 0 else None)
            ax.text(high + 0.008, y, f"{entry['auroc']:.3f}", va="center", fontsize=9, color=em.INK)
    ax.axvline(0.5, color=em.INK_2, linewidth=1.2, linestyle=(0, (4, 3)))
    ax.text(0.5, 1.005, "chance", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
            fontsize=8.5, color=em.INK_2)
    if len(groups) > 1:
        ax.axhline(len(groups) - 1.5, color=em.INK_2, linewidth=0.8)  # pooled row set apart
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(em.INK_2)
    ax.set_yticks(range(len(groups)), groups, fontsize=11, color=em.INK)
    ax.set_ylim(len(groups) - 0.5, -0.5)
    ax.set_xlim(min(0.45, lowest - 0.02), 1.06)
    ax.set_xticks([t for t in np.arange(0, 1.01, 0.1) if t >= ax.get_xlim()[0]])
    ax.tick_params(axis="x", colors=em.INK_2, labelsize=9, length=3)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=em.GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("AUROC, human against synthetic (line = 95 % interval)", color=em.INK_2, fontsize=10)
    fig.text(0.02, 1 - 0.3 / height, "Detection of each generator", fontsize=13, color=em.INK,
             fontweight="bold")
    fig.text(0.02, 1 - 0.55 / height, subtitle, fontsize=9, color=em.INK_2)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 1 - 0.62 / height),
               ncol=min(len(names), 3), frameon=False, fontsize=9.5, labelcolor=em.INK)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.95 / height))
    fig.savefig(out, dpi=dpi, facecolor=em.SURFACE)
    plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--detector", action="append", required=True, metavar="NAME=DIR",
                        help="an evaluate_mom.py --out-dir; repeat, at most 4")
    parser.add_argument("--aggregate", choices=("mean", "min", "percentile"), default="mean",
                        help="per-window -> song score")
    parser.add_argument("--percentile", type=float, default=5.0)
    parser.add_argument("--alpha", type=float, default=None,
                        help="content + style flow only: weight of log p(content)")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("figures/auroc"))
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args()
    if any("=" not in d for d in args.detector) or len(args.detector) > len(SERIES):
        parser.error(f"--detector takes NAME=DIR, at most {len(SERIES)} times")

    detectors, shared, generators, split = load_shared(args.detector)
    scores, labels = {}, {}
    for name, (run, records) in detectors.items():
        alpha = args.alpha if args.alpha is not None else run.get("alpha", 1.0)
        labels[name], view = em.views(alpha, run.get("kind", "disentangled"))["score"]
        scores[name] = em.song_scores([records[k] for k in shared], view, args.aggregate,
                                      args.percentile)
        if any(np.isnan(v).any() for v in scores[name].values()):
            raise SystemExit(f"{name}: NaN scores")
    # a track key starts with its work id; same order as scores[...]["human"]
    works = np.array([song.split("_")[0] for source, song in shared if source == em.HUMAN])
    everything = {s: np.arange(len(v)) for s, v in next(iter(scores.values())).items()}
    draws = bootstrap(scores, works, generators, args.bootstrap, args.seed)

    groups = [*generators, ALL]
    results: dict[str, dict[str, dict]] = {}
    for name in detectors:
        points = aurocs(scores[name], everything, generators)
        results[name] = {g: {"auroc": points[i], "ci95": interval(draws[name][:, i])}
                         for i, g in enumerate(groups)}
        print(f"\n{name}: {labels[name]}, song = {args.aggregate}")
        for g, e in results[name].items():
            print(f"  {g:16s}{e['auroc']:.3f} [{e['ci95'][0]:.3f}, {e['ci95'][1]:.3f}]")
    differences = []
    for a, b in combinations(detectors, 2):
        print(f"\n{b} minus {a}, paired")
        for i, g in enumerate(groups):
            delta = results[b][g]["auroc"] - results[a][g]["auroc"]
            low, high = interval(draws[b][:, i] - draws[a][:, i])
            differences.append({"detector": b, "reference": a, "group": g, "delta": delta,
                                "ci95": [low, high]})
            print(f"  {g:16s}{delta:+.3f} [{low:+.3f}, {high:+.3f}]")

    args.out.mkdir(parents=True, exist_ok=True)
    n_human = len(works)
    song = f"{args.percentile:g}th percentile" if args.aggregate == "percentile" else args.aggregate
    plot(results, groups,
         f"human = {split}, {n_human} songs from {len(np.unique(works))} works · "
         f"song score = {song} over windows", args.out / "auroc_by_generator.png", args.dpi)
    report = {"human_split": split, "aggregate": song, "bootstrap": args.bootstrap,
              "songs": {s: len(v) for s, v in everything.items()}, "scores": labels,
              "auroc": results, "paired_differences": differences}
    path = args.out / "auroc_by_generator.json"
    path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
