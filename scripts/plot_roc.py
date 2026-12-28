#!/usr/bin/env python3
"""ROC curves of the detection flows, from songs evaluate_mom.py already scored.

A song is called synthetic when its score is at or below a threshold. Sweeping
the threshold traces, for each generator, the share of its songs caught (true
positives) against the share of human songs wrongly flagged (false positives).

    roc_{name}.png       one detector: a curve per generator, and all pooled
    roc_comparison.png   every detector's pooled curve on one pair of axes
                         (only with two or more detectors)
    roc_summary.json     AUROC, and the share caught at 5, 10 and 20 % false
                         positives

Each --detector is an evaluate_mom.py --out-dir (scores.jsonl and run.json). No
GPU and no audio. All detectors get the same --aggregate. The AUROC equals the
one evaluate_mom.py prints for the same settings.

The comparison is only fair on the same songs, so songs that some detector did
not score are left out of every detector, and counted.

Example:
    python scripts/plot_roc.py --aggregate mean --out figures/roc \\
        --detector "content + style (mqa-w100)=checkpoints/flow-mqa-w100/mom_eval" \\
        --detector "MERT-only=checkpoints/mert-flow-unfrozen/mom_eval"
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

sys.path.insert(0, str(Path(__file__).resolve().parent))

import evaluate_mom as em  # noqa: E402
from plot_flow_map import EXTRA_STYLE, GENERATOR_STYLE  # noqa: E402
from plot_training_curves import SERIES  # noqa: E402

FPRS = (0.05, 0.10, 0.20)
DASHES = ("-", (0, (6, 2)), (0, (2, 1.5)), (0, (6, 2, 1.5, 2)))  # a second cue beside color


def roc(human: np.ndarray, synthetic: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(false-positive rate, true-positive rate), from (0, 0) to (1, 1)."""
    thresholds = np.unique(np.concatenate([human, synthetic]))
    curves = [
        np.searchsorted(np.sort(values), thresholds, side="right") / len(values)
        for values in (human, synthetic)
    ]
    return tuple(np.concatenate([[0.0], c]) for c in curves)


def caught_at(fpr: np.ndarray, tpr: np.ndarray, limit: float) -> float:
    """Largest true-positive rate whose false-positive rate is within `limit`."""
    return float(tpr[fpr <= limit + 1e-12].max())


def load(directory: Path) -> tuple[dict, dict[tuple[str, str], dict]]:
    run_path = directory / "run.json"
    records = em.read_records(directory / "scores.jsonl")
    if not records or not run_path.exists():
        raise SystemExit(f"{directory} holds no scores; run evaluate_mom.py with it as --out-dir")
    run = json.loads(run_path.read_text(encoding="utf-8"))
    return run, {(r["source"], r["song"]): r for r in records if r["windows"]}


def load_shared(specs: list[str]) -> tuple[dict, list[tuple[str, str]], list[str], str]:
    """NAME=DIR specs -> (detectors, songs all of them scored, generators, human split)."""
    detectors = {name: load(Path(path)) for name, path in (d.rsplit("=", 1) for d in specs)}
    splits = {run["human_split"] for run, _ in detectors.values()}
    if len(splits) > 1:
        raise SystemExit(f"the detectors were scored on different human splits: {sorted(splits)}")
    shared = set.intersection(*(set(records) for _, records in detectors.values()))
    for name, (_, records) in detectors.items():
        if len(records) > len(shared):
            print(f"note: {len(records) - len(shared)} songs of {name!r} left out, "
                  "not scored by every detector")
    present = {source for source, _ in shared}
    generators = [g for g in em.GENERATORS if g in present]
    generators += sorted(present - set(generators) - {em.HUMAN})
    if em.HUMAN not in present or not generators:
        raise SystemExit("need human and synthetic songs scored by every detector")
    return detectors, sorted(shared), generators, splits.pop()


def new_axes(title: str, subtitle: str):
    fig, ax = plt.subplots(figsize=(6.6, 7.0), facecolor=em.SURFACE)
    fig.subplots_adjust(left=0.11, right=0.97, bottom=0.08, top=0.89)
    ax.set_facecolor(em.SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(em.INK_2)
    ax.plot([0, 1], [0, 1], color=em.INK_2, linewidth=1, linestyle=(0, (1, 3)))
    ax.text(0.5, 0.475, "chance", rotation=45, rotation_mode="anchor", ha="center", va="top",
            transform_rotates_text=True, color=em.INK_2, fontsize=8.5)
    ax.grid(color=em.GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_aspect("equal")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.005)
    ax.tick_params(colors=em.INK_2, labelsize=9, length=3)
    ax.set_xlabel("human songs wrongly flagged (false-positive rate)", color=em.INK_2, fontsize=10)
    ax.set_ylabel("synthetic songs caught (true-positive rate)", color=em.INK_2, fontsize=10)
    fig.text(0.02, 0.965, title, color=em.INK, fontsize=13, fontweight="bold")
    fig.text(0.02, 0.935, subtitle, color=em.INK_2, fontsize=9)
    return fig, ax


def finish(fig, ax, path: Path, dpi: int) -> None:
    ax.legend(loc="lower right", frameon=True, facecolor=em.SURFACE, edgecolor="none",
              framealpha=0.9, fontsize=9.5, labelcolor=em.INK, handlelength=3)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor=em.SURFACE)
    plt.close(fig)
    print(f"wrote {path}")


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
                        help="content + style flow only: weight of log p(content) "
                        "(default: the one it was trained with)")
    parser.add_argument("--out", type=Path, default=Path("figures/roc"))
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args()
    if any("=" not in d for d in args.detector) or len(args.detector) > len(SERIES):
        parser.error(f"--detector takes NAME=DIR, at most {len(SERIES)} times")
    detectors, shared, generators, split = load_shared(args.detector)
    song_score = (f"{args.percentile:g}th percentile" if args.aggregate == "percentile"
                  else args.aggregate)
    summary, pooled = {}, {}
    for name, (run, records) in detectors.items():
        alpha = args.alpha if args.alpha is not None else run.get("alpha", 1.0)
        label, view = em.views(alpha, run.get("kind", "disentangled"))["score"]
        scores = em.song_scores([records[k] for k in shared], view, args.aggregate,
                                args.percentile)
        human = scores[em.HUMAN]
        groups = {g: scores[g] for g in generators}
        groups["all generators"] = np.concatenate(list(groups.values()))
        fig, ax = new_axes(name, f"score = {label}, {song_score} over windows · human = {split}, "
                                 f"{len(human)} songs")
        entry = {"score": label, "aggregate": song_score, "human_split": split,
                 "human_songs": len(human), "groups": {}}
        print(f"\n{name}: {label}, song = {song_score}")
        print(f"{'':16s}{'songs':>7s}{'AUROC':>8s}" + "".join(f"{f'@ {f:.0%}':>8s}" for f in FPRS))
        extra = [g for g in generators if g not in GENERATOR_STYLE]
        for i, (group, synthetic) in enumerate(groups.items()):
            if np.isnan(human).any() or np.isnan(synthetic).any():
                raise SystemExit(f"{name}: NaN scores among {group} or the human songs")
            fpr, tpr = roc(human, synthetic)
            auroc = em.auroc(human, synthetic)
            caught = {f"{f:g}": caught_at(fpr, tpr, f) for f in FPRS}
            entry["groups"][group] = {"songs": len(synthetic), "auroc": auroc, "tpr_at_fpr": caught}
            print(f"{group:16s}{len(synthetic):7d}{auroc:8.3f}"
                  + "".join(f"{c:8.1%}" for c in caught.values()))
            if group == "all generators":
                color, width, dash = em.INK, 2.8, "-"
                pooled[name] = (fpr, tpr, auroc)
            else:
                color = (GENERATOR_STYLE.get(group)
                         or EXTRA_STYLE[extra.index(group) % len(EXTRA_STYLE)])[0]
                width, dash = 2.0, DASHES[i % len(DASHES)]
            ax.plot(fpr, tpr, color=color, linewidth=width, linestyle=dash,
                    label=f"{group}, AUROC {auroc:.3f}")
        summary[name] = entry
        slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
        finish(fig, ax, args.out / f"roc_{slug}.png", args.dpi)

    if len(pooled) > 1:
        fig, ax = new_axes("ROC by detector, all generators pooled",
                           f"{song_score} over windows · human = {split} · same songs for every detector")
        for (name, (fpr, tpr, auroc)), color, dash in zip(pooled.items(), SERIES, DASHES):
            ax.plot(fpr, tpr, color=color, linewidth=2.4, linestyle=dash,
                    label=f"{name}, AUROC {auroc:.3f}")
        finish(fig, ax, args.out / "roc_comparison.png", args.dpi)
    (args.out / "roc_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.out / 'roc_summary.json'}")


if __name__ == "__main__":
    main()
