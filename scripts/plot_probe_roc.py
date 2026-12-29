#!/usr/bin/env python3
"""ROC curves of the supervised probes, next to the human-only flow.

One panel per scored generator. Each panel has a curve per probe: the one trained
on that generator (solid, "own", on songs it never saw) and the three trained on
another one (dashed, transfer). --flow adds an evaluate_mom.py --out-dir in black.

evaluate_mert_probe.py keeps only AUROCs, and a ROC needs every song's score, so
this scores the probes again on the evaluation cache that script built. The probe
checkpoints and the cache are read from its .json. No MERT pass: seconds, with or
without a GPU. If the cache is gone (it lives on the instance's NVMe disk), run
evaluate_mert_probe.py again with the same checkpoints and no --codec-check first.

The AUROCs are checked against the .json: a mismatch stops the script.

The probes have seen synthetic music: a diagnostic, not a detector. They score
audio passed through their training codec, the flow the original audio.

Writes roc_probes.png and probe_scores.json (every song's score, so the figure can
be redrawn without the cache).

Example:
    python scripts/plot_probe_roc.py --out figures/probes \\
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
import torch  # noqa: E402

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR.parent))

import evaluate_mom as em  # noqa: E402
import track_mom as tm  # noqa: E402
from evaluate_mert_probe import load_probe, song_scores  # noqa: E402
from plot_flow_map import EXTRA_STYLE, GENERATOR_STYLE  # noqa: E402
from plot_roc import load, roc  # noqa: E402
from src.training import pick_device  # noqa: E402


def score_probes(report: dict, cache_root: Path, aggregate: str, device: torch.device) -> dict:
    """probe -> source -> {song: score}, human scoring higher."""
    if report["eval_songs_dropped_as_trained_on"]:
        raise SystemExit("the matrix left out songs a probe was trained on; not handled here")
    cache = tm.EvalCache(cache_root, device)
    out = {}
    for name, entry in report["probes"].items():
        model, _ = load_probe(Path(entry["checkpoint"]), device)
        with torch.no_grad():
            logits = torch.cat([model(chunk.float()) for chunk in cache.pooled.split(1024)])
        table = song_scores(cache.rows, (-logits).float().cpu().numpy(), set())
        out[name] = {
            source: dict(zip(e["songs"], map(float, e[aggregate]))) for source, e in table.items()
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--matrix", type=Path, required=True,
                        help="the .json evaluate_mert_probe.py wrote")
    parser.add_argument("--eval-cache", type=Path, default=None,
                        help="default: the cache named in the .json")
    parser.add_argument("--flow", default=None, metavar="NAME=DIR",
                        help="an evaluate_mom.py --out-dir, drawn in every panel")
    parser.add_argument("--aggregate", choices=("mean", "min"), default="mean",
                        help="per-window -> song score")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", type=Path, default=Path("figures/probes"))
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args()
    if args.flow and "=" not in args.flow:
        parser.error("--flow takes NAME=DIR")

    report = json.loads(args.matrix.read_text(encoding="utf-8"))
    cache_root = args.eval_cache or Path(report["eval_cache"])
    if not (cache_root / "pooled.npy").exists():
        raise SystemExit(f"no evaluation cache at {cache_root}; run evaluate_mert_probe.py again "
                         "with the same checkpoints (no --codec-check needed)")
    probes = score_probes(report, cache_root, args.aggregate, pick_device(args.device))
    generators = list(next(iter(report["matrix"].values())))

    for name, row in report["matrix"].items():
        for g in generators:
            human, synthetic = (np.array(list(probes[name][s].values())) for s in (em.HUMAN, g))
            got, want = em.auroc(human, synthetic), row[g][args.aggregate]["auroc"]
            if abs(got - want) > 2e-3:
                raise SystemExit(f"{name} on {g}: AUROC {got:.4f}, the matrix says {want:.4f}; "
                                 "the cache or the checkpoints are not the ones it used")

    flow_name, flow_scores = None, None
    if args.flow:
        flow_name, directory = args.flow.rsplit("=", 1)
        run, records = load(Path(directory))
        if run["human_split"] != report["human_split"]:
            raise SystemExit(f"{directory} was scored on {run['human_split']}, "
                             f"the probes on {report['human_split']}")
        view = em.views(run.get("alpha", 1.0), run.get("kind", "disentangled"))["score"][1]
        flow_scores = em.song_scores(list(records.values()), view, args.aggregate, 5.0)

    fig, axes = plt.subplots(2, 2, figsize=(10.4, 10.8), facecolor=em.SURFACE, squeeze=False)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.06, top=0.89, wspace=0.16, hspace=0.24)
    if len(generators) > axes.size:
        raise SystemExit(f"at most {axes.size} generators fit")
    names = list(probes)
    for ax in axes.flat[len(generators):]:
        ax.set_visible(False)
    for ax, g in zip(axes.flat, generators):
        ax.set_facecolor(em.SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.plot([0, 1], [0, 1], color=em.INK_2, linewidth=1, linestyle=(0, (1, 3)))
        for i, name in enumerate(names):
            own = report["matrix"][name][g]["seen"]
            human, synthetic = (np.array(list(probes[name][s].values())) for s in (em.HUMAN, g))
            color = (GENERATOR_STYLE.get(name) or EXTRA_STYLE[i % len(EXTRA_STYLE)])[0]
            ax.plot(*roc(human, synthetic), color=color, linewidth=2.6 if own else 1.8,
                    linestyle="-" if own else (0, (5, 2)),
                    label=f"probe trained on {name}{' (own)' if own else ''}, "
                          f"{em.auroc(human, synthetic):.3f}")
        if flow_scores is not None:
            human, synthetic = flow_scores[em.HUMAN], flow_scores[g]
            ax.plot(*roc(human, synthetic), color=em.INK, linewidth=2.6,
                    label=f"{flow_name}, {em.auroc(human, synthetic):.3f}")
        ax.set_title(f"scored on {g}", loc="left", color=em.INK, fontsize=11.5)
        ax.grid(color=em.GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_aspect("equal")
        ax.set_xlim(-0.01, 1)
        ax.set_ylim(0, 1.01)
        ax.tick_params(colors=em.INK_2, labelsize=8.5, length=3)
        ax.set_xlabel("human songs wrongly flagged", color=em.INK_2, fontsize=9.5)
        ax.set_ylabel("synthetic songs caught", color=em.INK_2, fontsize=9.5)
        ax.legend(loc="lower right", frameon=True, facecolor=em.SURFACE, edgecolor="none",
                  framealpha=0.9, fontsize=8.5, labelcolor=em.INK, title="AUROC",
                  title_fontsize=8.5)
    fig.text(0.02, 0.965, "Supervised linear probes against the human-only flow", color=em.INK,
             fontsize=14, fontweight="bold")
    fig.text(0.02, 0.938, f"{args.aggregate} over windows · human = {report['human_split']} · probes "
             f"on audio through {report['codec'] or 'no codec'}, the flow on the original audio",
             color=em.INK_2, fontsize=9.5)
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / "roc_probes.png", dpi=args.dpi, facecolor=em.SURFACE)
    plt.close(fig)
    (args.out / "probe_scores.json").write_text(
        json.dumps({"aggregate": args.aggregate, "human_split": report["human_split"],
                    "codec": report["codec"], "probes": probes}) + "\n", encoding="utf-8")
    print(f"wrote {args.out / 'roc_probes.png'} and {args.out / 'probe_scores.json'}")


if __name__ == "__main__":
    main()
