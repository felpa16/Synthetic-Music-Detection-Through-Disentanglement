#!/usr/bin/env python3
"""Train-vs-val loss curves (and per-epoch detection metrics) of a training run.

Reads the per-validation history a training script leaves in its checkpoint
directory and draws one panel per loss term, train and val on the same axes:

    history.jsonl       scripts/train_mert_flow.py, one line per epoch
    val_metrics.jsonl   scripts/train.py, one line per validation

A term is drawn when the history holds train/{term}, with val/{term} next to it
when that exists. Two terms of a run with style pairs (style_contrastive and
style_swap) are training-only: validation batches hold no style pairs. For the
same reason that run's train total contains them and its val total does not.
train_mert_flow.py measures both sides the same way (eval mode, fixed window
sets). train.py's train side is the running mean of the training losses since
the previous validation, in train mode: a real gap is visible, but it is not a
like-for-like comparison. In particular its contrastive term sees the negative
queue in training and only in-batch negatives in validation, so train
contrastive sits *above* val by construction.

When the history also holds metrics/* entries (train_mert_flow.py
--track-metrics), a second figure shows the MoM AUROC per epoch.

Both training scripts call this at the end of a run; it can also be run by hand
on any finished (or still running) run:

    python scripts/plot_training_curves.py checkpoints/mert-flow-frozen
    python scripts/plot_training_curves.py checkpoints/mqa-w100
    python scripts/plot_training_curves.py checkpoints/d-strict70 \\
        --title dual-contrastive --out-dir figures/losses-dual-contrastive
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

# Same chart surface and ink as scripts/evaluate_mom.py; series take the
# categorical slots in fixed order (train = 1, val = 2; generators 1-4).
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")
HISTORY_FILES = ("history.jsonl", "val_metrics.jsonl")
GENERATOR_ORDER = ("udio", "riffusion", "diffrhythm", "yue")  # evaluate_mom.GENERATORS


# Panel titles for the thesis; a term not listed here keeps its own name.
TERM_NAMES = {
    "total": "Total loss",
    "recon": "Reconstruction",
    "contrastive": "Contrastive, content",
    "style_contrastive": "Contrastive, style",
    "swap": "Cover-swap reconstruction",
    "style_swap": "Style-swap reconstruction",
    "cycle": "Latent cycle-consistency",
    "decorrelation": "Decorrelation",
    "nll": "NLL per dimension, flow",
    "nll_gaussian": "NLL per dimension, Gaussian",
}
TERM_ORDER = tuple(TERM_NAMES)


def read_history(path: Path) -> list[dict]:
    """One record per step. A resumed run repeats a step; the last one counts."""
    with open(path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    by_step = {r.get("step", i): r for i, r in enumerate(records)}
    return [by_step[step] for step in sorted(by_step)]


def find_history(run_dir: Path) -> Path:
    for name in HISTORY_FILES:
        if (run_dir / name).exists():
            return run_dir / name
    raise SystemExit(f"no {' or '.join(HISTORY_FILES)} in {run_dir}")


def loss_terms(records: list[dict]) -> list[str]:
    """Every loss with a train/ value, in TERM_ORDER, unknown ones last."""
    terms = {k[len("train/"):] for r in records for k in r if k.startswith("train/")}
    rank = {t: i for i, t in enumerate(TERM_ORDER)}
    return sorted(terms, key=lambda t: (rank.get(t, len(rank)), t))


def term_note(term: str, records: list[dict], queued: bool) -> str | None:
    """What makes a panel's two curves not comparable, if anything does."""
    keys = {k for r in records for k in r}
    if f"val/{term}" not in keys:
        return "training only: validation has no style pairs" if term.startswith("style_") \
            else "training only"
    if term == "total" and "train/style_contrastive" in keys:
        return "train includes the style terms, val does not"
    if term == "contrastive" and queued:
        return "train also ranks queued negatives, val only its batch"
    return None


def _style(ax, x_key: str) -> None:
    from matplotlib.ticker import MaxNLocator

    ax.set_facecolor(SURFACE)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel(x_key, color=INK_2, fontsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK_2, labelsize=9, length=3)


def _series(records: list[dict], x_key: str, key: str) -> tuple[list[float], list[float]]:
    points = [(r[x_key], r[key]) for r in records if key in r and r[key] is not None and math.isfinite(r[key])]
    return [p[0] for p in points], [p[1] for p in points]


def plot_losses(
    records: list[dict], out: Path, x_key: str, title: str, dpi: int = 160, queued: bool = False
) -> Path | None:
    """queued: training contrasted against a negative queue, which validation never does."""
    import matplotlib

    matplotlib.use("Agg")  # headless: this runs on an EC2 box with no display
    import matplotlib.pyplot as plt

    terms = loss_terms(records)
    if not terms:
        return None
    cols = min(3, len(terms))
    rows = math.ceil(len(terms) / cols)
    fig, axes = plt.subplots(
        rows, cols, figsize=(4.6 * cols, 3.2 * rows + 0.9), squeeze=False, facecolor=SURFACE
    )
    for ax, term in zip(axes.flat, terms):
        _style(ax, x_key)
        for side, color in (("train", SERIES[0]), ("val", SERIES[1])):
            xs, ys = _series(records, x_key, f"{side}/{term}")
            if xs:
                ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=3, label=side)
        note = term_note(term, records, queued)
        ax.set_title(TERM_NAMES.get(term, term), color=INK, fontsize=11, loc="left",
                     pad=18 if note else 6)
        if note:
            ax.text(0, 1.02, note, transform=ax.transAxes, color=INK_2, fontsize=8,
                    ha="left", va="bottom")
    for ax in list(axes.flat)[len(terms):]:
        ax.set_visible(False)
    legend = {}
    for ax in axes.flat:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            legend.setdefault(label, handle)
    fig.legend(list(legend.values()), list(legend), loc="upper right", frameon=False, ncol=2, fontsize=10,
               labelcolor=INK)
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, facecolor=SURFACE)
    plt.close(fig)
    return out


def plot_metrics(records: list[dict], out: Path, x_key: str, title: str, dpi: int = 160) -> Path | None:
    """AUROC (human vs. each generator, and pooled) per epoch."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = {k for r in records for k in r}
    found = {k.split("/")[2] for k in keys if k.startswith("metrics/auroc/") and k.endswith("/flow")} - {"all"}
    # fixed order, so a generator keeps its color from run to run
    generators = [g for g in GENERATOR_ORDER if g in found] + sorted(found - set(GENERATOR_ORDER))
    if not generators and "metrics/auroc/all/flow" not in keys:
        return None
    fig, ax = plt.subplots(figsize=(8.5, 4.6), facecolor=SURFACE)
    _style(ax, x_key)
    for i, generator in enumerate(generators):
        xs, ys = _series(records, x_key, f"metrics/auroc/{generator}/flow")
        ax.plot(xs, ys, color=SERIES[i % len(SERIES)], linewidth=2, marker="o", markersize=4,
                label=generator)
    xs, ys = _series(records, x_key, "metrics/auroc/all/flow")
    ax.plot(xs, ys, color=INK, linewidth=2.6, marker="o", markersize=5, label="all AI (flow)")
    xs, ys = _series(records, x_key, "metrics/auroc/all/gaussian")
    if xs:
        ax.plot(xs, ys, color=INK_2, linewidth=1.5, linestyle=(0, (4, 3)),
                label="all AI (Gaussian)")
    ax.set_ylabel("AUROC (human scores higher)", color=INK_2, fontsize=9)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="center left", bbox_to_anchor=(1.01, 0.5))
    human = next((r.get("metrics/human_split") for r in records if r.get("metrics/human_split")), None)
    subtitle = f"human = {human}, " if human else ""
    ax.set_title(f"{subtitle}min over windows; epoch 0 = before training",
                 color=INK_2, fontsize=9, loc="left")
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, facecolor=SURFACE)
    plt.close(fig)
    return out


def plot_run(
    run_dir: Path,
    x_key: str | None = None,
    title: str | None = None,
    out_dir: Path | None = None,
) -> list[Path]:
    """Draw every figure the run's history supports; returns the files written.

    Never raises on a plotting problem (a broken matplotlib must not cost a
    finished training run its exit status); it prints instead.
    """
    try:
        path = find_history(run_dir)
        records = read_history(path)
        if not records:
            print(f"plot: {path} is empty")
            return []
        x_key = x_key or ("epoch" if path.name == "history.jsonl" else "step")
        title, out_dir = title or run_dir.name, out_dir or run_dir
        info_path = run_dir / "run_info.json"  # train.py only
        info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
        written = [
            plot_losses(records, out_dir / "loss_curves.png", x_key,
                        f"{title}: train vs. val loss",
                        queued=bool(info.get("negative_queue"))),
            plot_metrics(records, out_dir / "metric_curves.png", x_key,
                         f"{title}: detection AUROC during training"),
        ]
        written = [w for w in written if w is not None]
        for w in written:
            print(f"plot: {w}")
        return written
    except Exception as exc:  # noqa: BLE001
        print(f"plot: failed ({type(exc).__name__}: {exc}); "
              f"rerun with python scripts/plot_training_curves.py {run_dir}")
        return []


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("run_dir", type=Path, help="checkpoint directory of the run")
    parser.add_argument("--x", choices=("epoch", "step"), help="x axis (default: per script)")
    parser.add_argument("--title", help="name of the run in the figure (default: its directory)")
    parser.add_argument("--out-dir", type=Path, help="default: the run's directory")
    args = parser.parse_args()
    if not plot_run(args.run_dir, args.x, args.title, args.out_dir):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
