#!/usr/bin/env python3
"""Retrieval mAP of the encoders: during training, and of the chosen checkpoints.

mAP is mean average precision: each song queries the others, and the songs that
share its group should be ranked first. Two groupings (covers of one work, songs
of one performer's album) times two token sets give four numbers:

                        covers (same content)      performers (same style)
    content tokens      content_work_map   high    content_performer_map  low
    style tokens        style_work_map     low     style_performer_map    high

Two figures, no GPU and no audio needed:

    map_training.png    the four numbers at every validation of each run
                        (val_metrics.jsonl), with the step of best.pt marked. A
                        run trained before a metric existed has no curve for it;
                        its panel says so.
    map_{split}.png     the four numbers of each run's best.pt on --split, from
                        eval_{split}.json (scripts/evaluate_encoder.py with
                        --style-manifest). For val50, best_metrics.json stands in
                        when that file is missing. The bars are drawn from zero,
                        and the chance level is marked.

The 95 % intervals resample works. evaluate_encoder.py computes them only for the
content tokens on covers, so only those bars have one. map_{split}.json holds the
plotted numbers.

Whatever --split is, the performer columns come from the same held-out
performers' pairs (build_style_manifest.py); --split changes the covers only.

Example:
    python scripts/plot_encoder_map.py --run mqa-w100=checkpoints/mqa-w100 \\
        --run dual-contrastive=checkpoints/d-strict70 --split test50 --out figures/map
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plot_training_curves import GRID, INK, INK_2, SERIES, SURFACE, read_history  # noqa: E402

COLORS = SERIES[:3]
CELLS = (  # (metric, title, what is wanted)
    ("content_work_map", "Content tokens, covers", "should be high"),
    ("style_performer_map", "Style tokens, performers", "should be high"),
    ("content_performer_map", "Content tokens, performers", "leakage, should be low"),
    ("style_work_map", "Style tokens, covers", "leakage, should be low"),
)


def load_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def random_map(works: list) -> float:
    """Expected mAP of a random ranking (experiments.md, "What a random encoder
    scores"). Same-recording candidates, which the metric drops, are ignored."""
    n, sizes = len(works), Counter(works)
    top = sum(1 / i for i in range(1, n + 1)) / n
    return sum(top + (sizes[w] - 1) / (n - 1) * (1 - top) for w in works) / n


def checkpoint_metrics(run: Path, split: str) -> dict:
    """{"values": {metric: mAP}, "ci": {metric: [lo, hi]}, "chance": {...}, "source": file}."""
    result = load_json(run / f"eval_{split}.json")
    source, ci, chance = f"eval_{split}.json", {}, {}
    if result is not None:
        metrics, prefix = result["metrics"], split
        ci = {k.split("/", 1)[1]: v for k, v in result["ci95"].items()}
        covers = random_map(result["queries"]["work"])
        chance = {"content_work_map": covers, "style_work_map": covers}
    elif split == "val50" and (run / "best_metrics.json").exists():
        metrics, prefix, source = load_json(run / "best_metrics.json"), "val", "best_metrics.json"
    else:
        raise SystemExit(
            f"no eval_{split}.json in {run}; run evaluate_encoder.py --checkpoint "
            f"{run}/best.pt --split {split} --style-manifest train_w100_strict"
        )
    performers = metrics.get(f"{prefix}/performer_map_chance")
    if performers is not None:
        chance |= {"content_performer_map": performers, "style_performer_map": performers}
    values = {m: metrics[f"{prefix}/{m}"] for m, _, _ in CELLS if f"{prefix}/{m}" in metrics}
    missing = [m for m, _, _ in CELLS if m not in values]
    if missing:
        print(f"warning: {run / source} has no {', '.join(missing)}; "
              "re-run evaluate_encoder.py with --style-manifest")
    return {"values": values, "ci": ci, "chance": chance, "source": str(run / source)}


def style_axes(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9, length=3)
    ax.set_axisbelow(True)


def titles(ax, title: str, want: str) -> None:
    ax.set_title(title, color=INK, fontsize=11, loc="left", pad=18)
    ax.text(0, 1.02, want, transform=ax.transAxes, color=INK_2, fontsize=9, va="bottom")


def save(fig, path: Path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {path}")


def plot_training(runs: dict[str, Path], out: Path, dpi: int) -> None:
    histories = {}
    for name, run in runs.items():
        path = run / "val_metrics.jsonl"
        if not path.exists():
            raise SystemExit(f"no {path}")
        histories[name] = read_history(path)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.4), facecolor=SURFACE, sharex=True)
    for ax, (metric, title, want) in zip(axes.flat, CELLS):
        style_axes(ax)
        ax.grid(color=GRID, linewidth=0.8)
        absent = []
        for (name, records), color in zip(histories.items(), COLORS):
            points = [(r["step"], r[f"val/{metric}"]) for r in records if f"val/{metric}" in r]
            if not points:
                absent.append(name)
                continue
            ax.plot(*zip(*points), color=color, linewidth=2, label=name)
            best = load_json(runs[name] / "best_metrics.json")
            if best and f"val/{metric}" in best:
                ax.plot(best["step"], best[f"val/{metric}"], "o", color=color, markersize=9,
                        markeredgecolor=SURFACE, markeredgewidth=2, zorder=4)
        ax.set_ylim(bottom=0)
        titles(ax, title, want)
        if absent:
            ax.text(0.98, 0.04, f"not recorded during training: {', '.join(absent)}",
                    transform=ax.transAxes, color=INK_2, fontsize=8.5, ha="right")
    for ax in axes[1]:
        ax.set_xlabel("training step", color=INK_2, fontsize=9)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1000:g}k"))
    for ax in axes[:, 0]:
        ax.set_ylabel("mAP on the validation split", color=INK_2, fontsize=9)
    legend = {}
    for ax in axes.flat:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            legend.setdefault(label, handle)
    fig.legend(list(legend.values()), list(legend), loc="upper right", ncol=len(legend),
               frameon=False, fontsize=10, labelcolor=INK)
    fig.suptitle("Retrieval mAP during training (dot = the checkpoint kept)", x=0.01, ha="left",
                 color=INK, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, out / "map_training.png", dpi)


def plot_checkpoints(runs: dict[str, Path], split: str, out: Path, dpi: int) -> None:
    results = {name: checkpoint_metrics(run, split) for name, run in runs.items()}
    names = list(results)
    highest = max(
        max(r["ci"].get(m, [v])[-1], v) for r in results.values() for m, v in r["values"].items()
    )
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 1.9 + 1.5 * len(names)), facecolor=SURFACE,
                             sharex=True, sharey=True)
    for ax, (metric, title, want) in zip(axes.flat, CELLS):
        style_axes(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        for y, (name, color) in enumerate(zip(names, COLORS)):
            value = results[name]["values"].get(metric)
            if value is None:
                ax.text(0.01 * highest, y, "not measured", va="center", fontsize=9, color=INK_2)
                continue
            ax.barh(y, value, height=0.55, color=color)
            edge, interval = value, results[name]["ci"].get(metric)
            if interval:
                ax.errorbar(value, y, xerr=[[value - interval[0]], [interval[1] - value]],
                            color=INK, elinewidth=1.4, capsize=4)
                edge = max(value, interval[1])
            ax.text(edge + 0.015 * highest, y, f"{value:.3f}", va="center", fontsize=10, color=INK)
        chances = [r["chance"][metric] for r in results.values() if metric in r["chance"]]
        if chances:
            ax.axvline(chances[0], color=INK_2, linewidth=1.2, linestyle=(0, (4, 3)))
        titles(ax, title, want)
        ax.set_yticks(range(len(names)), names, fontsize=10, color=INK)
        ax.set_xlim(0, 1.15 * highest)
    axes[0, 0].invert_yaxis()  # shared: the first --run on top
    for ax in axes[1]:
        ax.set_xlabel("mAP", color=INK_2, fontsize=9)
    fig.suptitle(f"Retrieval mAP of the kept checkpoints (covers: {split})", x=0.01, ha="left",
                 color=INK, fontsize=13, fontweight="bold")
    fig.text(0.01, 0.012, "dashed = a random ranking; whiskers = 95 % interval over works, "
             "computed for content tokens on covers only", fontsize=8.5, color=INK_2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    save(fig, out / f"map_{split}.png", dpi)
    (out / f"map_{split}.json").write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run", action="append", required=True, metavar="NAME=DIR",
                        help="checkpoint directory of a train.py run; repeat, at most 3")
    parser.add_argument("--split", default="test50", help="split of the second figure")
    parser.add_argument("--only", choices=("training", "checkpoints"))
    parser.add_argument("--out", type=Path, default=Path("figures/map"))
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args()
    if any("=" not in r for r in args.run) or len(args.run) > len(COLORS):
        parser.error(f"--run takes NAME=DIR, at most {len(COLORS)} times")
    runs = {name: Path(path) for name, path in (r.split("=", 1) for r in args.run)}
    if args.only != "checkpoints":
        plot_training(runs, args.out, args.dpi)
    if args.only != "training":
        plot_checkpoints(runs, args.split, args.out, args.dpi)


if __name__ == "__main__":
    main()
