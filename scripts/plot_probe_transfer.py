#!/usr/bin/env python3
"""Heatmap of the supervised probes: trained on one generator, tested on each.

Reads the matrix evaluate_mert_probe.py wrote (eval_{split}[_{chain}].json); no
GPU and no audio. A probe is a linear classifier on time-pooled MERT, trained to
tell human music from *one* generator. Rows are the probes, columns the
generator whose songs are scored, and a cell is the AUROC against held-out human
songs.

    outlined cells   the probe's own generator, on songs it never saw: can the
                     two be told apart at all?
    the others       transfer: do that generator's cues also give this one away?

--flow NAME=DIR adds a row, set apart, for a detection flow trained on human
music only (an evaluate_mom.py --out-dir): how much of what the probes find the
flow uses. Its songs are scored from the original audio, while the probes may
have been run through a common codec; the figure says which.

The probes have seen synthetic music, so they are a diagnostic, not a detector.
And human and synthetic songs come from different datasets, so part of the
separation may be the dataset rather than the synthesis (experiments.md, 13).

The color scale starts at 0.5, chance. Writes probe_transfer.png.

Example:
    python scripts/plot_probe_transfer.py --out figures/probes \\
        --matrix checkpoints/mert-probe-mp3-64k/eval_test50_mp3-64k-44100-2.json \\
        --flow "MERT-only flow=checkpoints/mert-flow-unfrozen/mom_eval"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import evaluate_mom as em  # noqa: E402
from plot_roc import load  # noqa: E402

RAMP = LinearSegmentedColormap.from_list(
    "auroc", ["#f4f8fe", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
)
GAP = 0.35  # rows between the probes and the flows


def flow_row(directory: Path, split: str, generators: list[str], aggregate: str,
             alpha: float | None) -> list[float]:
    run, records = load(directory)
    if run["human_split"] != split:
        raise SystemExit(f"{directory} was scored on {run['human_split']}, the probes on {split}")
    view = em.views(alpha if alpha is not None else run.get("alpha", 1.0),
                    run.get("kind", "disentangled"))["score"][1]
    scores = em.song_scores(list(records.values()), view, aggregate, 5.0)
    missing = [s for s in (em.HUMAN, *generators) if s not in scores]
    if missing:
        raise SystemExit(f"{directory} holds no songs of {', '.join(missing)}")
    return [em.auroc(scores[em.HUMAN], scores[g]) for g in generators]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--matrix", type=Path, required=True,
                        help="the .json evaluate_mert_probe.py wrote")
    parser.add_argument("--flow", action="append", default=[], metavar="NAME=DIR",
                        help="add an evaluate_mom.py --out-dir as a row; repeatable")
    parser.add_argument("--aggregate", choices=("mean", "min"), default="mean",
                        help="per-window -> song score")
    parser.add_argument("--alpha", type=float, default=None,
                        help="content + style flow only: weight of log p(content)")
    parser.add_argument("--out", type=Path, default=Path("figures/probes"))
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args()
    if any("=" not in f for f in args.flow):
        parser.error("--flow takes NAME=DIR")
    if not args.matrix.exists():
        raise SystemExit(f"no {args.matrix}; evaluate_mert_probe.py writes it")
    report = json.loads(args.matrix.read_text(encoding="utf-8"))
    matrix = report["matrix"]
    held = {g for row in matrix.values() for g in row}
    columns = [g for g in em.GENERATORS if g in held] + sorted(held - set(em.GENERATORS))
    names = [g for g in columns if g in matrix] + [n for n in matrix if n not in columns]

    # (y, row label, AUROCs, intervals or None, which cells the probe trained on)
    rows = [
        (float(i), name, [matrix[name][g][args.aggregate]["auroc"] for g in columns],
         [matrix[name][g][args.aggregate]["ci95"] for g in columns],
         [matrix[name][g]["seen"] for g in columns])
        for i, name in enumerate(names)
    ]
    for i, spec in enumerate(args.flow):
        name, directory = spec.rsplit("=", 1)
        values = flow_row(Path(directory), report["human_split"], columns, args.aggregate, args.alpha)
        rows.append((len(names) + GAP + i, name, values, None, [False] * len(columns)))

    bottom = rows[-1][0] + 1
    width, height = 3.4 + 1.45 * len(columns), 2.0 + 0.85 * bottom
    fig, ax = plt.subplots(figsize=(width, height), facecolor=em.SURFACE)
    ax.set_facecolor(em.SURFACE)
    norm = Normalize(0.5, 1.0)
    for y, _, values, intervals, seen in rows:
        for x, value in enumerate(values):
            ax.add_patch(Rectangle((x, y), 1, 1, facecolor=RAMP(norm(value)),
                                   edgecolor=em.SURFACE, linewidth=2))
            ink = "#ffffff" if value >= 0.78 else em.INK  # where the ramp turns dark
            ax.text(x + 0.5, y + (0.42 if intervals else 0.5), f"{value:.3f}", ha="center",
                    va="center", fontsize=12, color=ink)
            if intervals:
                ax.text(x + 0.5, y + 0.74, f"[{intervals[x][0]:.2f}, {intervals[x][1]:.2f}]",
                        ha="center", va="center", fontsize=8, color=ink)
            if seen[x]:
                ax.add_patch(Rectangle((x + 0.04, y + 0.05), 0.92, 0.90, fill=False,
                                       edgecolor="#eb6834", linewidth=2.5, zorder=3))
    ax.set_xlim(0, len(columns))
    ax.set_ylim(bottom, 0)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xticks(np.arange(len(columns)) + 0.5, columns, fontsize=11, color=em.INK)
    ax.set_yticks([y + 0.5 for y, *_ in rows],
                  [f"probe: {name}" if i < len(names) else name
                   for i, (_, name, *_) in enumerate(rows)], fontsize=11, color=em.INK)
    ax.set_xlabel("generator whose songs are scored", fontsize=9.5, color=em.INK_2, labelpad=8)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    song = f"song score = {args.aggregate} over windows"
    fig.text(0.02, 1 - 0.3 / height, "What a classifier trained on one generator detects",
             fontsize=13, color=em.INK, fontweight="bold")
    fig.text(0.02, 1 - 0.55 / height,
             f"AUROC against {report['songs'][em.HUMAN]} human songs ({report['human_split']}) · {song}",
             fontsize=9, color=em.INK_2)
    note = (f"outlined = the generator the probe trained on, on songs it never saw · "
            f"probe audio: {report.get('codec') or 'original'}")
    if args.flow:
        note += "\nflow: trained on human music only, scored on original audio"
    fig.text(0.02, 0.12 / height, note, fontsize=8.5, color=em.INK_2, va="bottom", linespacing=1.4)
    fig.tight_layout(rect=(0, 0.55 / height, 1, 1 - 0.65 / height))
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=RAMP), ax=ax, fraction=0.035, pad=0.03)
    bar.set_label("AUROC (0.5 = chance)", fontsize=9, color=em.INK_2)
    bar.ax.tick_params(colors=em.INK_2, labelsize=8)
    bar.outline.set_visible(False)

    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / "probe_transfer.png"
    fig.savefig(out, dpi=args.dpi, facecolor=em.SURFACE)
    plt.close(fig)
    for _, name, values, *_ in rows:
        print(f"{name:20s}" + "".join(f"{g} {v:.3f}  " for g, v in zip(columns, values)))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
