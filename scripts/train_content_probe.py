#!/usr/bin/env python3
"""Can cached MERT features be mapped to a content space? One contrastive loss, nothing else.

In every encoder run so far the content contrastive loss flattens early
(experiments.md, section 37). This removes everything that could be in its way:
one linear layer (or a small MLP, --layers) on cached, time-pooled MERT, trained
only with the supervised contrastive loss.

What counts as a positive. Sharing a work is not enough: two windows of covers
can be different sections of the song. A positive is a pair of 20 s windows that
passed scripts/filter_covers.py at --min-corr (0.70), so both caches must be built
with cache_pooled_mert.py --aligned-anchors from a filtered manifest. Any other
cache is refused.

A batch is one verified pair from each of --works-per-batch works. Every window is
an anchor with one positive, its partner, and the windows of all the other works as
negatives. No unverified cover of the anchor's work is in the batch, so none has to
be called a positive or a negative. With one positive, SupCon is the same formula
as InfoNCE; sup_con takes more of them once more are verified.

What is tracked, every --eval-every steps, on verified pairs only:

  train/supcon, val/supcon   the loss on fixed batches of one shape (one pair from
                             each of up to 50 works) from each side, in eval mode.
                             Chance is ln(2 x works - 1), all similarities equal;
                             the lower bound is 0
  val/content_pair_map       1 / rank of the partner among the windows of the other
                             works (src/metrics.py), averaged; 1 = always first
  val/content_pair_recall@1  how often it is first

Step 0 is scored before any training. A random linear layer nearly preserves
cosines, so step 0 is roughly what MERT gives for free, and the exact raw values
(each standardized layer, and their mean) are printed next to it. The question is
how far training moves from *there*, not from chance.

--encoders takes eval_{split}.json files that evaluate_encoder.py wrote on the same
split. They are drawn as reference lines and compared query by query.

--style-cache (cache_pooled_mert.py --style-val) adds val/content_performer_map: how
well the embedding finds another song of the same album. Covers share genre and era,
so an embedding can find them partly by style; a content embedding should score high
on the covers and LOW here. Same windows and metric as train.validate_style().

Handicaps of the encoder runs, to add one at a time (experiments.md, section 38):

  --negative-queue N   train.py's contrastive setup: only the A windows are anchors,
                       their positives and N queued negatives come from a momentum
                       copy, and no gradient reaches either. With --works-per-batch 3
                       it is run D's content loss
  --raw-input          no per-layer standardization, as the encoders receive MERT
  --embed-dim 256      the width in which the encoders' tokens are compared

Writes {checkpoint-dir}/history.jsonl, summary.json, curves.png, best.pt (highest
val pair mAP) and last.pt.

Examples:
    python scripts/train_content_probe.py --train-cache $CACHE/train-strict70 \\
        --val-cache $CACHE/val50-strict70 --checkpoint-dir checkpoints/content-probe/l1 \\
        --encoders checkpoints/mqa-w100/eval_val50_strict.json
    # a small MLP
    python scripts/train_content_probe.py --train-cache $CACHE/train-strict70 \\
        --val-cache $CACHE/val50-strict70 --checkpoint-dir checkpoints/content-probe/l2 \\
        --layers 2
    # run D's contrastive setup: as many pairs as 1,000 default steps
    python scripts/train_content_probe.py --train-cache $CACHE/train-strict70 \\
        --val-cache $CACHE/val50-strict70 --checkpoint-dir checkpoints/content-probe/batch3-queue \\
        --works-per-batch 3 --negative-queue 2700 --lr 2e-4 --steps 87372 --eval-every 2500
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR.parent))

from plot_training_curves import INK, INK_2, SERIES, SURFACE, _style  # noqa: E402
from src.data.pooled_cache import PooledCache  # noqa: E402
from src.losses import ContentQueue, mil_nce, sup_con  # noqa: E402
from src.metrics import bootstrap_over_works, content_retrieval  # noqa: E402
from src.models.content_probe import ContentProbe  # noqa: E402
from src.training import pick_device  # noqa: E402
from train_mert_probe import fit_layer_norm  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--train-cache", type=Path, required=True,
                        help="cache_pooled_mert.py --split train_w100_strict --aligned-anchors 4")
    parser.add_argument("--val-cache", type=Path, required=True,
                        help="cache_pooled_mert.py --split val50_strict --aligned-anchors 1")
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--min-corr", type=float, default=0.7,
                        help="refuse a cache whose pairs were filtered below this")
    parser.add_argument("--encoders", type=Path, nargs="*", default=[],
                        help="eval_{split}.json files to compare with")
    parser.add_argument("--style-cache", type=Path,
                        help="cache_pooled_mert.py --style-val: also measure the style left")
    parser.add_argument("--negative-queue", type=int, default=0,
                        help="> 0: queue and momentum copy, as in the encoder runs")
    parser.add_argument("--queue-momentum", type=float, default=0.999)
    parser.add_argument("--raw-input", action="store_true",
                        help="do not standardize the MERT layers")
    parser.add_argument("--layers", type=int, default=1, help="1 = linear")
    parser.add_argument("--hidden-dim", type=int, default=2048, help="used from 2 layers on")
    parser.add_argument("--embed-dim", type=int, default=8 * 1024)
    parser.add_argument("--works-per-batch", type=int, default=256,
                        help="one verified pair each: 256 works = 512 windows")
    parser.add_argument("--temperature", type=float, default=0.1, help="as in the encoder runs")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--mix-lr", type=float, default=1e-2, help="for the 25 layer weights")
    parser.add_argument("--weight-decay", type=float, default=1e-2, help="on weight matrices")
    parser.add_argument("--stats-windows", type=int, default=50000,
                        help="training windows the layer standardization is fitted on")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def open_verified(root: Path, min_corr: float) -> PooledCache:
    """A cache, if every window pair in it passed the correlation filter."""
    cache = PooledCache(root)
    corr = cache.meta.get("min_corr")
    if corr is None or corr < min_corr:
        raise SystemExit(
            f"{root}: its pairs are not verified at window correlation >= {min_corr} "
            f"(min_corr: {corr}). Build it with cache_pooled_mert.py --aligned-anchors from a "
            f"manifest written by filter_covers.py --min-corr {min_corr}"
        )
    return cache


class VerifiedPairs:
    """The verified (A row, B row) window pairs of an aligned cache, by work."""

    def __init__(self, cache: PooledCache) -> None:
        rows = cache.rows()
        self.recordings = [r["key"] for r in rows]
        self.work_of = np.array([int(key.split("_")[0]) for key in self.recordings])

        points: dict[tuple[int, int], dict[str, int]] = defaultdict(dict)
        for i, r in enumerate(rows):
            points[r["pair"], r["anchor"]][r["side"]] = i

        # work -> cover pair -> its aligned points. The cache's order is kept: it is
        # the order in which evaluate_encoder.py scores the pairs.
        by_work: dict[int, dict[int, list]] = defaultdict(lambda: defaultdict(list))
        self.pairs: list[tuple[int, int]] = []  # the first aligned point of each pair
        for (pair, _), sides in points.items():
            if len(sides) < 2:  # one side failed to decode
                continue
            window = (sides["a"], sides["b"])
            aligned_points = by_work[int(self.work_of[window[0]])][pair]
            if not aligned_points:
                self.pairs.append(window)
            aligned_points.append(window)
        self.by_work = {work: list(pairs.values()) for work, pairs in by_work.items()}
        self.works = np.array(sorted(self.by_work))

    def batch(self, n_works: int, rng: np.random.Generator) -> np.ndarray:
        """(2, n) rows: one random verified pair of each of n random works."""
        drawn = []
        for work in rng.permutation(self.works)[:n_works]:
            pairs = self.by_work[int(work)]
            points = pairs[rng.integers(len(pairs))]
            drawn.append(points[rng.integers(len(points))])
        return np.array(drawn, dtype=np.int64).T


def batch_loss(z: torch.Tensor, temperature: float) -> torch.Tensor:
    """SupCon over a flattened batch() of n pairs: rows i and i + n are partners."""
    itself = torch.eye(len(z), dtype=torch.bool, device=z.device)
    partner = itself.roll(len(z) // 2, dims=1)
    return sup_con(z, z, positive=partner, ignore=itself, temperature=temperature)


@torch.no_grad()
def embed(model: ContentProbe, x: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
    return torch.cat([model(part.float()) for part in x.split(chunk)])


@torch.no_grad()
def standardized(model: ContentProbe, x: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
    """(B, L, D) layers as the probe receives them: what it is compared with, untrained."""
    return torch.cat([model.standardize(part.float()).half() for part in x.split(chunk)])


class MomentumKeys:
    """train.py's contrastive loss for the probe: queued negatives, momentum keys."""

    def __init__(self, model: ContentProbe, size: int, momentum: float, embed_dim: int,
                 device: torch.device) -> None:
        self.keys = copy.deepcopy(model).requires_grad_(False)
        self.queue = ContentQueue(size, embed_dim).to(device)
        self.momentum = momentum

    def loss(self, model: ContentProbe, x_a: torch.Tensor, x_b: torch.Tensor,
             works: torch.Tensor, temperature: float) -> torch.Tensor:
        with torch.no_grad():
            positives = self.keys(x_b)
        loss = mil_nce(model(x_a), positives[:, None], temperature, works, self.queue.negatives())
        self.queue.push(positives, works)  # after the loss: a key is never its own negative
        return loss

    @torch.no_grad()
    def update(self, model: ContentProbe) -> None:
        for key, online in zip(self.keys.parameters(), model.parameters()):
            key.lerp_(online, 1.0 - self.momentum)


class EvalSet:
    """A fixed set of cache rows on the device, and fixed batches over them."""

    def __init__(
        self, cache: PooledCache, rows: np.ndarray, batches: list[np.ndarray],
        device: torch.device,
    ) -> None:
        self.x = torch.from_numpy(cache.gather(rows)).half().to(device)
        # rows is sorted, so this is the position of each batch row in self.x
        self.batches = [
            torch.from_numpy(np.searchsorted(rows, b.ravel())).to(device) for b in batches
        ]

    @torch.no_grad()
    def loss(self, z: torch.Tensor, temperature: float) -> float:
        return float(np.mean([float(batch_loss(z[b], temperature)) for b in self.batches]))


class Retrieval:
    """Per query, 1 / rank of the verified partner among the other works' windows."""

    def __init__(self, val: VerifiedPairs) -> None:
        a, b = np.array(val.pairs).T
        ids = {key: i for i, key in enumerate(sorted(set(val.recordings)))}
        track = np.array([ids[key] for key in val.recordings])
        self.a, self.b = torch.from_numpy(a), torch.from_numpy(b)
        self.works = torch.from_numpy(val.work_of[a])
        self.tracks = torch.from_numpy(track[a]), torch.from_numpy(track[b])

    def __call__(self, z: torch.Tensor) -> torch.Tensor:
        """(Q,) reciprocal ranks, from one embedding per row of the cache."""
        z = F.normalize(z.float(), dim=-1).cpu()
        return content_retrieval(z[self.a], z[self.b], self.works, *self.tracks)["pair_rr"]

    def random(self) -> float:
        """The expected value of a random ranking: 1/rank averaged over every rank."""
        n_ranks = 1 + (self.works[:, None] != self.works[None, :]).sum(dim=1)
        return float(np.mean([np.mean(1.0 / np.arange(1, n + 1)) for n in n_ranks.tolist()]))


class PerformerRetrieval:
    """mAP of finding a song's album-mate among the mates of all held-out performers."""

    def __init__(self, cache: PooledCache, device: torch.device) -> None:
        if not cache.meta.get("style_val"):
            raise SystemExit(f"{cache.root}: not a cache_pooled_mert.py --style-val cache")
        rows = cache.rows()
        pairs: dict[int, dict[str, int]] = defaultdict(dict)
        for i, r in enumerate(rows):
            pairs[r["pair"]][r["side"]] = i
        windows = [(p["a"], p["b"]) for p in pairs.values() if len(p) == 2]
        self.a, self.b = torch.tensor(windows).T
        self.performers = torch.tensor([rows[a]["performer"] for a, _ in windows])
        self.x = torch.from_numpy(cache.gather(np.arange(len(cache)))).half().to(device)

    def __call__(self, z: torch.Tensor) -> float:
        z, n = F.normalize(z.float(), dim=-1).cpu(), len(self.a)
        distinct = torch.arange(n)  # every window is its own recording
        result = content_retrieval(
            z[self.a], z[self.b], self.performers, distinct, distinct + n
        )
        return float(result["work_ap"].mean())


def read_encoders(
    paths: list[Path], split: str, seed: int, works: list[int]
) -> dict[str, torch.Tensor]:
    """Run name -> its reciprocal ranks on the very queries of the validation cache."""
    encoders = {}
    for path in paths:
        result = json.loads(path.read_text(encoding="utf-8"))
        if (result["split"], result["seed"]) != (split, seed):
            raise SystemExit(f"{path}: split {result['split']}, seed {result['seed']}; "
                             f"the validation cache is {split}, seed {seed}")
        if "pair_rr" not in result["queries"]:
            raise SystemExit(f"{path} predates content_pair_map; rerun evaluate_encoder.py")
        if result["queries"]["work"] != works:
            raise SystemExit(f"{path}: not the same queries as the validation cache")
        encoders[path.parent.name] = torch.tensor(result["queries"]["pair_rr"])
    return encoders


def plot(
    history: list[dict], chance: float, references: dict[str, float], title: str, out: Path
) -> None:
    import matplotlib

    matplotlib.use("Agg")  # headless: this runs on an EC2 box with no display
    import matplotlib.pyplot as plt

    steps = [r["step"] for r in history]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.6), facecolor=SURFACE)
    style = "val/content_performer_map"

    def reference(ax, value: float, label: str, x: float = 0.99, ha: str = "right") -> None:
        ax.axhline(value, color=INK_2, linewidth=1, linestyle=(0, (4, 3)))
        ax.text(x, value, label, transform=ax.get_yaxis_transform(), ha=ha,
                va="bottom", fontsize=8, color=INK_2)

    for ax in (left, right):
        _style(ax, "step")
    for side, color in (("train", SERIES[0]), ("val", SERIES[1])):
        left.plot(steps, [r[f"{side}/supcon"] for r in history], color=color, linewidth=2,
                  marker="o", markersize=3, label=side)
    reference(left, chance, "chance: all similarities equal")
    left.set_ylim(bottom=0)
    left.set_title("SupCon loss on verified pairs", color=INK, fontsize=11, loc="left")
    left.legend(frameon=False, fontsize=9, labelcolor=INK, loc="best")

    right.plot(steps, [r["val/content_pair_map"] for r in history], color=SERIES[1], linewidth=2,
               marker="o", markersize=3, label="verified cover (high is good)")
    if style in history[0]:
        right.plot(steps, [r[style] for r in history], color=SERIES[2], linewidth=2,
                   marker="o", markersize=3, label="album-mate: style kept (low is good)")
        right.legend(frameon=False, fontsize=9, labelcolor=INK, loc="best")
    for i, (label, value) in enumerate(references.items()):
        # alternate sides: two references may land close to each other
        x, ha = (0.99, "right") if i % 2 == 0 else (0.4, "center")
        reference(right, value, label, x, ha)
    right.set_ylim(bottom=0)
    right.set_title("Retrieval on held-out music (mAP); lines: covers", color=INK, fontsize=11,
                    loc="left")

    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    history_path = args.checkpoint_dir / "history.jsonl"
    if history_path.exists():
        raise SystemExit(f"{history_path} exists: this directory holds another run")
    device = pick_device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    train_cache = open_verified(args.train_cache, args.min_corr)
    val_cache = open_verified(args.val_cache, args.min_corr)
    for key in ("window_seconds", "model_name", "codec"):
        if train_cache.meta.get(key) != val_cache.meta.get(key):
            raise SystemExit(f"the caches differ in {key}: {train_cache.meta.get(key)!r} "
                             f"and {val_cache.meta.get(key)!r}")
    if val_cache.meta["split"].startswith("test50"):
        raise SystemExit("--val-cache is test50; choices are made on val50")
    train, val = VerifiedPairs(train_cache), VerifiedPairs(val_cache)
    shared = set(train.work_of.tolist()) & set(val.work_of.tolist())
    if shared:
        raise SystemExit(f"{len(shared)} works are in both caches, e.g. {sorted(shared)[:3]}")
    if min(len(train.works), len(val.works)) < 2:
        raise SystemExit("each cache needs verified pairs of at least two works")
    for name, cache, side in (("train", train_cache, train), ("val", val_cache, val)):
        print(f"{name}[{cache.meta['split']}]: {len(side.pairs)} verified pairs "
              f"(corr >= {cache.meta['min_corr']}), {len(cache) // 2} aligned points, "
              f"{len(side.works)} works, {len(set(side.recordings))} recordings")
    retrieval = Retrieval(val)
    encoders = read_encoders(
        args.encoders, val_cache.meta["split"], val_cache.meta["seed"], retrieval.works.tolist()
    )

    model = ContentProbe(
        train_cache.n_layers, train_cache.dim, args.embed_dim, args.layers, args.hidden_dim
    ).to(device)
    stats_rows = np.sort(rng.choice(
        len(train_cache), min(args.stats_windows, len(train_cache)), replace=False
    ))
    if not args.raw_input:
        mean, std = fit_layer_norm(train_cache, stats_rows, device)
        model.layer_mean.copy_(mean)
        model.layer_std.copy_(std)
    print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M "
          f"({args.layers} layer(s), output {args.embed_dim})")

    # Fixed evaluation batches, of one shape on both sides; val50 has the fewer works.
    eval_rng = np.random.default_rng(args.seed + 1)
    n_works = min(50, len(val.works), len(train.works))
    val_batches = [val.batch(n_works, eval_rng) for _ in range(args.eval_batches)]
    train_batches = [train.batch(n_works, eval_rng) for _ in range(args.eval_batches)]
    val_set = EvalSet(val_cache, np.arange(len(val_cache)), val_batches, device)
    train_set = EvalSet(train_cache, np.unique(np.stack(train_batches)), train_batches, device)
    layers = standardized(model, val_set.x)  # no training at all: each layer, and their mean
    per_layer = [float(retrieval(layers[:, i]).mean()) for i in range(layers.shape[1])]
    raw = retrieval(layers.float().mean(dim=1))
    performer, raw_performer = None, None
    if args.style_cache is not None:
        performer = PerformerRetrieval(PooledCache(args.style_cache), device)
        raw_performer = performer(standardized(model, performer.x).float().mean(dim=1))
        print(f"style kept, val performer mAP: raw MERT {raw_performer:.4f} "
              f"({len(performer.a)} same-album pairs)")
    chance = math.log(2 * n_works - 1)
    references = {
        "raw MERT, no training": float(raw.mean()),
        **{name: float(ranks.mean()) for name, ranks in encoders.items()},
        "random ranking": retrieval.random(),
    }
    print(f"evaluation batches: one pair of each of {n_works} works; SupCon chance {chance:.3f}")
    print("val pair mAP: " + ", ".join(f"{k} {v:.4f}" for k, v in references.items()))
    print("raw MERT per layer: " + "  ".join(f"{i}:{v:.3f}" for i, v in enumerate(per_layer)))

    matrices = [p for p in model.net.parameters() if p.ndim == 2]
    biases = [p for p in model.net.parameters() if p.ndim == 1]
    optimizer = torch.optim.AdamW([
        {"params": matrices, "lr": args.lr, "weight_decay": args.weight_decay},
        {"params": biases, "lr": args.lr, "weight_decay": 0.0},
        {"params": [model.logits], "lr": args.mix_lr, "weight_decay": 0.0},
    ])
    warmup = min(100, max(args.steps // 10, 1))

    def lr_lambda(step: int) -> float:  # linear warmup, cosine decay to 10 %
        if step < warmup:
            return (step + 1) / warmup
        progress = min((step - warmup) / max(args.steps - warmup, 1), 1.0)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    settings = json.loads(json.dumps(vars(args), default=str))
    history: list[dict] = []
    best: dict = {"map": -1.0}

    def evaluate(step: int, running: float | None) -> None:
        model.eval()
        z_val = embed(model, val_set.x)
        ranks = retrieval(z_val)
        rec = {
            "step": step,
            "train/supcon": train_set.loss(embed(model, train_set.x), args.temperature),
            "val/supcon": val_set.loss(z_val, args.temperature),
            "val/content_pair_map": float(ranks.mean()),
            "val/content_pair_recall@1": float((ranks == 1).float().mean()),
            "mix/weights": [round(float(w), 5) for w in model.weights()],
        }
        if performer is not None:
            rec["val/content_performer_map"] = performer(embed(model, performer.x))
        if running is not None:
            rec["train_running/supcon"] = running  # training batches: another shape
        model.train()
        history.append(rec)
        with open(history_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        top = sorted(enumerate(rec["mix/weights"]), key=lambda kv: -kv[1])[:3]
        print(f"step {step:6d}  supcon train {rec['train/supcon']:.4f} val {rec['val/supcon']:.4f}  "
              f"val pair mAP {rec['val/content_pair_map']:.4f} "
              f"R@1 {rec['val/content_pair_recall@1']:.4f}"
              + (f"  performer mAP {rec['val/content_performer_map']:.4f}" if performer else "") +
              f"  top layers {', '.join(f'{i}:{w:.3f}' for i, w in top)}", flush=True)
        checkpoint = {
            "kind": "content_probe", "model": model.state_dict(), "step": step,
            "args": settings, "metrics": rec, "chance": chance, "references": references,
        }
        torch.save(checkpoint, args.checkpoint_dir / "last.pt")
        if rec["val/content_pair_map"] > best["map"]:
            best.update(map=rec["val/content_pair_map"], step=step, ranks=ranks, rec=rec)
            torch.save(checkpoint, args.checkpoint_dir / "best.pt")

    momentum = None
    if args.negative_queue:
        momentum = MomentumKeys(
            model, args.negative_queue, args.queue_momentum, args.embed_dim, device
        )
        print(f"contrastive setup of train.py: {args.works_per_batch} anchors per step, "
              f"{args.negative_queue} queued negatives, momentum {args.queue_momentum}")

    evaluate(0, None)
    started, running, since = time.time(), 0.0, 0
    for step in range(1, args.steps + 1):
        rows = train.batch(args.works_per_batch, rng)
        x = torch.from_numpy(train_cache.gather(rows.ravel())).to(device)
        if momentum is None:
            loss = batch_loss(model(x), args.temperature)
        else:
            works = torch.from_numpy(train.work_of[rows[0]]).to(device)
            loss = momentum.loss(model, *x.chunk(2), works, args.temperature)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        if momentum is not None:
            momentum.update(model)
        running, since = running + float(loss.detach()), since + 1
        if step % args.eval_every == 0 or step == args.steps:
            evaluate(step, running / since)
            running, since = 0.0, 0
    print(f"{args.steps} steps in {(time.time() - started) / 60:.1f} min")

    works = retrieval.works.numpy()

    def scored(values: torch.Tensor) -> dict:  # intervals resample works
        return {"value": float(values.mean()), "ci95": bootstrap_over_works(values, works)}

    others = {"raw MERT": raw, **encoders}
    summary = {
        "best_step": best["step"],
        "best": best["rec"],
        "pair_map": {k: scored(v) for k, v in {"probe": best["ranks"], **others}.items()},
        "probe_minus": {k: scored(best["ranks"] - v) for k, v in others.items()},
        "performer_map": {
            "probe": best["rec"].get("val/content_performer_map"), "raw MERT": raw_performer,
        },
        "raw_map_per_layer": per_layer,
        "random_map": references["random ranking"],
        "supcon_chance": chance,
        "settings": settings,
    }
    (args.checkpoint_dir / "summary.json").write_text(
        json.dumps(summary, indent=1) + "\n", encoding="utf-8"
    )
    for title, key, sign in (
        (f"val pair mAP at the best step ({best['step']})", "pair_map", ""),
        ("probe minus, query by query", "probe_minus", "+"),
    ):
        print(f"\n{title}, 95 % CI over {len(val.works)} works:")
        for name, r in summary[key].items():
            low, high = r["ci95"]
            print(f"  {name:24s} {r['value']:{sign}.4f} [{low:{sign}.4f}, {high:{sign}.4f}]")
    if performer is not None:
        print(f"\nstyle kept at that step, performer mAP: probe "
              f"{best['rec']['val/content_performer_map']:.4f}, raw MERT {raw_performer:.4f}")
    try:
        plot(history, chance, references, args.checkpoint_dir.name,
             args.checkpoint_dir / "curves.png")
        print(f"wrote {args.checkpoint_dir}/curves.png")
    except Exception as exc:  # noqa: BLE001 - a broken matplotlib must not fail a finished run
        print(f"plot failed ({type(exc).__name__}: {exc}); the numbers are in {history_path}")


if __name__ == "__main__":
    main()
