#!/usr/bin/env python3
"""Confusion matrix of a blind style-listening session, partial verdicts included.

Reads a folder judged with scripts/listen_artist_pairs.py (pairs.csv with the
same_style column filled in, and key.csv) and shows what each kind of pair
was judged as:

                        listener's verdict
                        y (same style)   p (partly)   n (different)
    same performer          .                .              .
    different performers    .                .              .

Rows are the truth. A positive is two recordings by the same performer (same
album, or released less than a year apart); a control is two recordings by
two different performers. Columns are the listener's verdict. Partial verdicts
get a column of their own instead of being folded into y or n, so the figure
shows where the listener hesitated, which the 0.5 weighting of --score hides.

Each cell shows its count and its share of the row, and is shaded by the
share on a fixed 0-1 scale, so figures from different sessions compare. Rows
can differ in size (the first session had 40 positives against 14 controls
until `listen_artist_pairs.py --add-controls 26`), so the share is the number
to compare across rows, not the count. To the right of each row is
the score `listen_artist_pairs.py --score` prints (y = 1, p = 0.5, n = 0).

--by-relation splits the positives into same_album and within_year, the split
section 26 of experiments.md gates on.

Needs only numpy and matplotlib (no torch), so it runs on the Mac against the
synced folder.

Output: the matrix printed to the terminal, and the figure written to
DIR/confusion.png (confusion_by_relation.png with --by-relation; --out
overrides).

Examples:
    python scripts/plot_listen_confusion.py data/results/listen-artist-pairs
    python scripts/plot_listen_confusion.py data/results/listen-artist-pairs \\
        --by-relation --format pdf
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: this also runs on an EC2 box with no display

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# The verdict letters of listen_artist_pairs.py and what its --score counts
# each as. Duplicated rather than imported: importing that script loads torch.
VERDICTS = ("y", "p", "n")
VERDICT_SCORE = {"y": 1.0, "p": 0.5, "n": 0.0}
VERDICT_LABELS = {"y": "same style\n(y)", "p": "partly\n(p)", "n": "different\n(n)"}

ROW_LABELS = {
    "positive": "same performer",
    "same_album": "same performer,\nsame album",
    "within_year": "same performer,\nwithin a year",
    "control": "different\nperformers",
}

# Chart surface and ink, painted explicitly (same convention as
# scripts/plot_phase1_weights.py).
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"

# Sequential blue, steps 100 -> 700: one hue, light to dark, the lightest
# step meaning "near zero" so empty cells recede toward the surface.
RAMP = LinearSegmentedColormap.from_list(
    "row_share",
    ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"],
)
# Above this share a cell is dark enough that its text switches to the surface color.
DARK_CELL = 0.5


def read_judgments(directory: Path) -> tuple[list[tuple[str, str]], int]:
    """(relation, verdict) for every judged pair, and how many are unjudged.

    Verdicts are parsed as listen_artist_pairs.py's --score parses them: the
    first letter, lower-cased, so "Y", "yes" and "p " all count.
    """
    with open(directory / "pairs.csv", newline="", encoding="utf-8") as f:
        verdicts = {
            int(r["pair"]): r["same_style"].strip().lower()[:1]
            for r in csv.DictReader(f)
        }
    with open(directory / "key.csv", newline="", encoding="utf-8") as f:
        relations = {int(r["pair"]): r["relation"] for r in csv.DictReader(f)}
    judged = [
        (relations[pair], verdict)
        for pair, verdict in sorted(verdicts.items())
        if verdict in VERDICT_SCORE
    ]
    return judged, len(verdicts) - len(judged)


def confusion(
    judged: list[tuple[str, str]], by_relation: bool
) -> tuple[list[str], np.ndarray]:
    """Row names (positives first, control last) and the (rows, 3) count matrix."""

    def row_of(relation: str) -> str:
        if relation == "control":
            return "control"
        return relation if by_relation else "positive"

    rows = sorted({row_of(r) for r, _ in judged}, key=lambda r: (r == "control", r))
    counts = np.zeros((len(rows), len(VERDICTS)), dtype=int)
    for relation, verdict in judged:
        counts[rows.index(row_of(relation)), VERDICTS.index(verdict)] += 1
    return rows, counts


def row_scores(counts: np.ndarray) -> np.ndarray:
    weights = np.array([VERDICT_SCORE[v] for v in VERDICTS])
    return counts @ weights / counts.sum(axis=1)


def report(rows: list[str], counts: np.ndarray, unjudged: int) -> None:
    totals = counts.sum(axis=1)
    scores = row_scores(counts)
    print(f"{'':<16}" + "".join(f"{v:>11}" for v in VERDICTS) + f"{'n':>6}{'score':>8}")
    for name, row, total, score in zip(rows, counts, totals, scores):
        cells = "".join(f"{c:>4} ({c / total:>4.0%})" for c in row)
        print(f"{name:<16}{cells}{total:>6}{score:>8.2f}")
    if unjudged:
        print(f"({unjudged} pairs without a y/p/n verdict ignored)")


def draw(rows: list[str], counts: np.ndarray, note: str) -> plt.Figure:
    totals = counts.sum(axis=1)
    shares = counts / totals[:, None]
    scores = row_scores(counts)
    n_rows, n_cols = counts.shape

    height = 1.05 * n_rows + 1.9
    figure, ax = plt.subplots(figsize=(7.4, height), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    # surface-colored cell edges are the gap between adjacent fills
    ax.pcolormesh(
        shares, cmap=RAMP, vmin=0.0, vmax=1.0, edgecolors=SURFACE, linewidth=3
    )
    ax.set_xlim(0, n_cols)
    ax.set_ylim(n_rows, 0)  # first row on top

    for i in range(n_rows):
        for j in range(n_cols):
            ink = SURFACE if shares[i, j] > DARK_CELL else INK
            ax.text(
                j + 0.5, i + 0.42, f"{counts[i, j]}", ha="center", va="center",
                fontsize=15, weight="bold", color=ink,
            )
            ax.text(
                j + 0.5, i + 0.74, f"{shares[i, j]:.0%} of row", ha="center",
                va="center", fontsize=8.5, color=ink,
            )
        ax.text(
            n_cols + 0.08, i + 0.5, f"score {scores[i]:.2f}", ha="left",
            va="center", fontsize=9.5, color=INK_2,
        )

    ax.set_xticks(np.arange(n_cols) + 0.5, [VERDICT_LABELS[v] for v in VERDICTS])
    ax.xaxis.tick_top()
    ax.set_yticks(
        np.arange(n_rows) + 0.5,
        [f"{ROW_LABELS.get(r, r)}\nn = {t}" for r, t in zip(rows, totals)],
    )
    ax.tick_params(length=0, labelsize=9.5, colors=INK_2)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("listener's verdict", fontsize=9.5, color=INK_2, labelpad=8)
    ax.xaxis.set_label_position("top")
    ax.set_ylabel("what the pair is", fontsize=9.5, color=INK_2, labelpad=8)

    figure.suptitle(
        "Blind style judgments", x=0.01, ha="left", fontsize=14, color=INK,
        weight="bold", y=0.99,
    )
    figure.text(0.01, 1 - 0.42 / height, note, ha="left", fontsize=9, color=INK_2)
    figure.tight_layout(rect=(0, 0, 1, 1 - 0.62 / height))
    return figure


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "directory", type=Path,
        help="a judged listen_artist_pairs.py folder (pairs.csv and key.csv)",
    )
    parser.add_argument(
        "--by-relation", action="store_true",
        help="split the positives into same_album and within_year rows",
    )
    parser.add_argument("--out", type=Path, default=None, help="default: in DIR")
    parser.add_argument("--format", default="png", choices=("png", "pdf", "svg"))
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args()

    judged, unjudged = read_judgments(args.directory)
    if not judged:
        raise SystemExit(f"{args.directory / 'pairs.csv'} has no y/p/n verdicts yet")
    rows, counts = confusion(judged, args.by_relation)
    report(rows, counts, unjudged)

    note = f"{args.directory} · {len(judged)} pairs judged blind"
    if unjudged:
        note += f", {unjudged} without a verdict left out"
    note += " · score: y = 1, p = 0.5, n = 0"
    figure = draw(rows, counts, note)
    suffix = "_by_relation" if args.by_relation else ""
    out = args.out or args.directory / f"confusion{suffix}.{args.format}"
    figure.savefig(out, dpi=args.dpi, facecolor=SURFACE, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
