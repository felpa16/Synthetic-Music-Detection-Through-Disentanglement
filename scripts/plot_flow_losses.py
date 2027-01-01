#!/usr/bin/env python3
"""Training and validation NLL of the detection flows, one figure per flow.

The loss of a flow is its negative log-likelihood on human music, drawn here in
nats per dimension. Lower = the flow finds the music more likely. The dashed line
is the Gaussian baseline of the same run on the same validation windows, so the
gap between it and the validation curve is what the flow adds to a Gaussian.

Each --flow is NAME=PATH, and PATH decides how it is read:

    a directory with history.jsonl    train_mert_flow.py, train_style_flow.py
    a .log file                       console output of train_flow.py
    any other directory               TensorBoard events of train_flow.py, which
                                      writes no history (searched recursively)

The two kinds measure the training side differently. history.jsonl holds the NLL
of a fixed set of training windows after every epoch, in the same mode as
validation, so the train-val gap is the overfitting. train_flow.py only logged
the loss of single batches while the weights were moving; the curve is their mean
over each tenth of an epoch, noisier and slightly behind.

The dot marks the epoch of the checkpoint used: lowest validation NLL when the
directory holds style_flow_best.pt, the last epoch otherwise.

Do not compare the NLL of two flows: each models other features, and the
MERT-only flow also trains its layer mix, so its features change with the epoch.
Compare detectors by AUROC.

Writes flow_loss_{name}.png per flow to --out. No GPU.

Example:
    python scripts/plot_flow_losses.py --out figures/flow-losses \\
        --flow "content + style (mqa-w100)=runs/flow-mqa-w100" \\
        --flow "MERT-only=checkpoints/mert-flow-unfrozen" \\
        --flow "style only (dual-contrastive)=checkpoints/style-flow-d70"
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plot_training_curves import GRID, INK, INK_2, SERIES, SURFACE, read_history  # noqa: E402

STEP_RE = re.compile(r"^epoch (\d+) step (\d+)/\d+\s+(.*)$")
TERM_RE = re.compile(r"((?:val/)?nll_\w+)=(-?[\d.]+)")
# train_flow.py's losses: (its name, panel title)
FACTORIZED = (("nll_style", "Style given content, log p(style | content)"),
              ("nll_content", "Content, log p(content)"))
BINS_PER_EPOCH = 10

Curve = tuple[np.ndarray, np.ndarray]  # epochs, nats per dimension
# {"title", "train": Curve, "val": Curve, "gaussian": Curve, "kept": epoch}
Panel = dict


def curve(points: list[tuple[float, float]]) -> Curve:
    points = [p for p in points if p[1] is not None and math.isfinite(p[1])]
    return np.array([p[0] for p in points]), np.array([p[1] for p in points])


def from_history(directory: Path) -> tuple[list[Panel], str]:
    records = read_history(directory / "history.jsonl")

    def series(key: str) -> Curve:
        return curve([(r["epoch"], r[key]) for r in records if key in r])

    val = series("val/nll")
    if not len(val[0]):
        raise SystemExit(f"{directory}/history.jsonl has no val/nll")
    best = (directory / "style_flow_best.pt").exists()
    kept = float(val[0][np.argmin(val[1])] if best else val[0][-1])
    panel = {"title": "Flow", "train": series("train/nll"), "val": val,
             "gaussian": series("val/nll_gaussian"), "kept": kept}
    return [panel], "train = fixed training windows, scored after each epoch"


def read_log(path: Path) -> dict[str, list[tuple[int, float]]]:
    """train_flow.py's console output -> {tag: [(step, value)]}, tags as in TensorBoard."""
    out: dict[str, dict[int, float]] = {}
    step = 0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = STEP_RE.match(line.strip())
        if match:
            step = int(match.group(2))
        # a validation line has no step: it belongs to the last one logged
        for tag, value in TERM_RE.findall(match.group(3) if match else line):
            out.setdefault(tag if tag.startswith("val/") else f"train/{tag}", {})[step] = float(value)
    return {tag: sorted(v.items()) for tag, v in out.items()}


def read_events(directory: Path) -> dict[str, list[tuple[int, float]]]:
    """TensorBoard scalars under a directory; a step logged twice keeps the later value."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    folders = sorted({p.parent for p in directory.rglob("events.out.tfevents.*")})
    events: dict[str, list] = {}
    used = []
    for folder in folders:
        accumulator = EventAccumulator(str(folder), size_guidance={"scalars": 0})
        accumulator.Reload()
        tags = [t for t in accumulator.Tags()["scalars"] if t.split("/")[-1].startswith("nll_")]
        if any(t.endswith("/nll_style") for t in tags):
            used.append(folder)
            for tag in tags:
                events.setdefault(tag, []).extend(accumulator.Scalars(tag))
    if not used:
        raise SystemExit(f"no train_flow.py run under {directory}: neither history.jsonl nor "
                         "TensorBoard events with nll_style")
    if len(used) > 1:
        print(f"note: joining {len(used)} event folders as one resumed run. If they are separate "
              "runs, pass one of them:\n" + "\n".join(f"    {f}" for f in used))
    out = {}
    for tag, found in events.items():
        by_step = {e.step: e.value for e in sorted(found, key=lambda e: e.wall_time)}
        out[tag] = sorted(by_step.items())
    return out


def from_factorized(path: Path, dims: int) -> tuple[list[Panel], str]:
    scalars = read_log(path) if path.is_file() else read_events(path)
    val_steps = [step for step, _ in scalars.get("val/nll_style", [])]
    if not val_steps or "train/nll_style" not in scalars:
        raise SystemExit(f"{path} holds no training and validation nll_style")
    # one validation per epoch, at its end; a log's steps are rounded down to the
    # last one printed, so take the average spacing
    per_epoch = val_steps[-1] / len(val_steps)

    def validation(name: str) -> Curve:
        return curve([(s / per_epoch, v / dims) for s, v in scalars.get(f"val/{name}", [])])

    def training(name: str) -> Curve:
        bins: dict[int, list[float]] = {}
        for step, value in scalars.get(f"train/{name}", []):
            if math.isfinite(value):
                bins.setdefault(int(step / per_epoch * BINS_PER_EPOCH), []).append(value / dims)
        return curve([((b + 0.5) / BINS_PER_EPOCH, float(np.mean(v)))
                      for b, v in sorted(bins.items())])

    empty = curve([])
    panels = [
        {"title": title, "train": training(name), "val": validation(name),
         "gaussian": validation("nll_gaussian") if name == "nll_style" else empty,
         "kept": float(len(val_steps))}
        for name, title in FACTORIZED
    ]
    return panels, "train = batches seen during training, averaged over each tenth of an epoch"


def y_limits(panel: Panel) -> tuple[float, float]:
    """Range of everything from epoch 0.5 on: the untrained flow would flatten the rest."""
    values = np.concatenate([
        y[x >= 0.5] for x, y in (panel["train"], panel["val"], panel["gaussian"])
    ])
    low, high = float(values.min()), float(values.max())
    pad = 0.08 * ((high - low) or 1.0)
    return low - pad, high + pad


def draw(name: str, panels: list[Panel], note: str, out: Path, dpi: int) -> None:
    width = 6.8 if len(panels) == 1 else 5.4 * len(panels)
    fig, axes = plt.subplots(1, len(panels), figsize=(width, 5.0), squeeze=False,
                             facecolor=SURFACE)
    legend: dict = {}
    for ax, panel in zip(axes.flat, panels):
        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(INK_2)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK_2, labelsize=9, length=3)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("epoch", color=INK_2, fontsize=9)

        x, y = panel["gaussian"]
        if len(x):
            ax.plot(x, y, color=INK_2, linewidth=1.6, linestyle=(0, (4, 3)),
                    label="Gaussian baseline (validation)")
        ax.plot(*panel["train"], color=SERIES[0], linewidth=2, label="train")
        ax.plot(*panel["val"], color=SERIES[1], linewidth=2, marker="o", markersize=4,
                label="validation")
        x, y = panel["val"]
        at = int(np.argmin(np.abs(x - panel["kept"])))
        ax.plot(x[at], y[at], "o", color=SERIES[1], markersize=11, markeredgecolor=INK,
                markeredgewidth=1.5, label="checkpoint used")

        low, high = y_limits(panel)
        ax.set_ylim(low, high)
        start = max((c[1][0] for c in (panel["train"], panel["val"]) if len(c[1])))
        if start > high:
            ax.text(0.03, 0.985, f"↑ starts at {start:.2f}, off the scale", transform=ax.transAxes,
                    color=INK_2, fontsize=8.5, va="top")
        ax.set_title(panel["title"], color=INK, fontsize=11, loc="left")
        for handle, label in zip(*ax.get_legend_handles_labels()):
            legend.setdefault(label, handle)
    axes[0, 0].set_ylabel("negative log-likelihood (nats per dimension)", color=INK_2, fontsize=9)
    fig.text(0.02, 0.945, f"{name}: flow loss", color=INK, fontsize=13, fontweight="bold")
    fig.text(0.02, 0.9, note, color=INK_2, fontsize=8.5)
    fig.legend(list(legend.values()), list(legend), loc="lower center", frameon=False,
               ncol=len(legend) if len(panels) > 1 else 2, fontsize=9.5, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.07 if len(panels) > 1 else 0.12, 1, 0.89))
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    path = out / f"flow_loss_{slug}.png"
    fig.savefig(path, dpi=dpi, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--flow", action="append", required=True, metavar="NAME=PATH",
                        help="one flow's run; repeatable")
    parser.add_argument("--dims", type=int, default=2048,
                        help="train_flow.py only: dimensions of each token set (8 x 256), to "
                        "turn its nats into nats per dimension")
    parser.add_argument("--out", type=Path, default=Path("figures/flow-losses"))
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args()
    if any("=" not in f for f in args.flow):
        parser.error("--flow takes NAME=PATH")
    args.out.mkdir(parents=True, exist_ok=True)
    for spec in args.flow:
        name, location = spec.rsplit("=", 1)
        path = Path(location)
        if not path.exists():
            raise SystemExit(f"{name}: no {path}")
        history = path / "history.jsonl"
        panels, note = from_history(path) if history.exists() else from_factorized(path, args.dims)
        print(f"\n{name}")
        for panel in panels:
            x, y = panel["val"]
            at = int(np.argmin(np.abs(x - panel["kept"])))
            line = f"  {panel['title']}: validation {y[at]:.4f} nats/dim at epoch {x[at]:.0f}"
            if len(panel["gaussian"][1]):
                line += f", Gaussian {panel['gaussian'][1][at]:.4f}"
            print(line + f"; lowest {y.min():.4f} at epoch {x[np.argmin(y)]:.0f}")
        draw(name, panels, note, args.out, args.dpi)


if __name__ == "__main__":
    main()
