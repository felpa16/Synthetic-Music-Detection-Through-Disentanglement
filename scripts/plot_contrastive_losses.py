#!/usr/bin/env python3
"""The content contrastive loss of two encoder runs and of the linear probe, over time.

Left panel, three runs that solve the same task (3 songs per step, a queue of 2,700):

    d-strict70              dual-contrastive, every loss
    d-contrastive-only      the same without reconstruction, swaps and cycle
    content-probe/all       one linear layer with the encoders' contrastive setup

Right panel, on its own because its loss ranks fewer candidates:

    content-probe/base      the linear layer as first trained, 256 pairs per step

Every point is the mean training loss since the previous point, which both trainers
log at each validation. The losses share the vertical axis, but the two panels do not
have the same chance level: compare each line with its own dashed one. Validation
losses are left out: the encoders rank 3 candidates there and the probe 59.

Also printed, to compare the runs at equal steps: the losses of the left panel, the
probe's pair mAP on val50_strict at the same steps, and the encoders' pair mAP with
the step of the checkpoint it was measured on.

    python scripts/plot_contrastive_losses.py
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

from plot_training_curves import INK, INK_2, SERIES, SURFACE, _series, _style, read_history


@dataclass(frozen=True)
class Run:
    label: str
    history: str  # under --checkpoints
    key: str
    color: str


ENCODERS = (
    Run("dual-contrastive (d-strict70)",
        "d-strict70/val_metrics.jsonl", "train/contrastive", SERIES[0]),
    Run("dual-contrastive, contrastive losses only",
        "d-contrastive-only/val_metrics.jsonl", "train/contrastive", SERIES[1]),
)
PROBE_SAME_SETUP = Run("linear layer, same contrastive setup (all)",
                       "content-probe/all/history.jsonl", "train_running/supcon", SERIES[2])
PROBE = Run("linear layer (base)",
            "content-probe/base/history.jsonl", "train_running/supcon", SERIES[3])

# (title, candidates each anchor ranks, runs). The encoders also rank 3 album-mates,
# and windows of the anchor's own work are left out: both change chance by < 0.01.
PANELS = (
    ("Same task: about 2,700 candidates", 2703, (*ENCODERS, PROBE_SAME_SETUP)),
    ("Linear layer as first trained: 511 candidates", 511, (PROBE,)),
)


def load(root: Path) -> dict[Run, list[dict]]:
    runs = [run for _, _, panel in PANELS for run in panel]
    missing = [str(root / run.history) for run in runs if not (root / run.history).exists()]
    if missing:
        raise SystemExit("missing logs:\n  " + "\n  ".join(missing))
    return {run: read_history(root / run.history) for run in runs}


def plot(histories: dict[Run, list[dict]], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    fig, axes = plt.subplots(
        1, 2, figsize=(12, 5.4), sharey=True, facecolor=SURFACE,
        gridspec_kw={"width_ratios": (2, 1)},
    )
    for ax, (title, candidates, runs) in zip(axes, PANELS):
        _style(ax, "training step")
        ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        for run in runs:
            xs, ys = _series(histories[run], "step", run.key)
            ax.plot(xs, ys, color=run.color, linewidth=2, marker="o", markersize=4,
                    label=run.label)
        chance = math.log(candidates)
        ax.axhline(chance, color=INK_2, linewidth=1.5, linestyle=(0, (4, 3)))
        ax.text(0.99, chance + 0.08, f"guessing {chance:.1f}", color=INK_2, fontsize=9,
                ha="right", va="bottom", transform=ax.get_yaxis_transform())
        ax.set_title(title, color=INK, fontsize=11, loc="left")
    axes[0].set_ylim(0, 8.8)
    axes[0].set_ylabel("contrastive loss, training batches", color=INK_2, fontsize=9)
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -0.14), frameon=False, fontsize=10,
                   labelcolor=INK)
    fig.suptitle("Content contrastive loss during training", x=0.01, ha="left", color=INK,
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out}")


def print_table(root: Path, histories: dict[Run, list[dict]]) -> None:
    """The left panel at the steps its three runs share, and what each run scored."""
    runs = (*ENCODERS, PROBE_SAME_SETUP)
    losses = [dict(zip(*_series(histories[run], "step", run.key))) for run in runs]
    pair_map = dict(
        zip(*_series(histories[PROBE_SAME_SETUP], "step", "val/content_pair_map"))
    )
    print("\ncontrastive loss on training batches, and the linear layer's val pair mAP")
    print(f"{'step':>7}  {'d-strict70':>10}  {'contr.-only':>11}  {'linear':>6}  {'linear mAP':>10}")
    for step in sorted(set.intersection(*(set(series) for series in losses))):
        full, only, linear = (series[step] for series in losses)
        print(f"{step:>7,}  {full:>10.3f}  {only:>11.3f}  {linear:>6.3f}  "
              f"{pair_map.get(step, math.nan):>10.3f}")

    print("\nencoders, pair mAP on val50_strict")
    for run in ENCODERS:
        path = (root / run.history).with_name("eval_val50_strict.json")
        if not path.exists():
            print(f"  {path} is missing")
            continue
        result = json.loads(path.read_text(encoding="utf-8"))
        name = "val50_strict/content_pair_map"
        low, high = result["ci95"][name]
        print(f"  {result['checkpoint']} (step {result['step']:,}): "
              f"{result['metrics'][name]:.3f} [{low:.3f}, {high:.3f}]")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--out", type=Path,
                        default=Path("figures/contrastive-losses/contrastive_losses.png"))
    args = parser.parse_args()
    histories = load(args.checkpoints)
    print_table(args.checkpoints, histories)
    plot(histories, args.out)


if __name__ == "__main__":
    main()
