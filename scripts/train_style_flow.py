#!/usr/bin/env python3
"""Unconditional flow log p(style) on one encoder's 8 style tokens, human only.

The detector picked by scripts/compare_latents.py (experiments.md, section 28):
no content, one encoder. See src/models/style_flow.py for the density.

1. Tokens. Every --train-split track, 4 windows of 20 s each (~203 k windows), is
   encoded once into --train-cache: MERT, then the encoder. This is the long
   part; it resumes by shard if interrupted.
2. Training runs on the cached tokens, on the GPU. Epoch 0 is the
   full-covariance Gaussian, because the flow starts at the identity.
3. After every epoch: NLL (nats per dimension, fixed noise) on the val50 human
   windows and on as many training windows; and AUROC of val50 against the dev
   generators, from the evaluation cache compare_latents.py built.

Checkpoints: style_flow_last.pt, and style_flow_best.pt, the epoch with the
lowest *human* val50 NLL. The AUROCs are there to watch, never to choose an
epoch: that would select on the generators. Train NLL falling while val NLL
rises is overfitting; if epoch 0 stays best, the Gaussian is the detector.

Score a finished model with evaluate_mom.py --flow-checkpoint ... --aggregate mean.

Example:
    python -u scripts/train_style_flow.py \\
        --encoder-checkpoint checkpoints/d-strict70/best.pt \\
        --train-cache $CACHE/style-d70/train \\
        --eval-cache $CACHE/latents-mqa-d70/eval --data-root $DATA
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR.parent))

import evaluate_mert_probe as emp  # noqa: E402
import evaluate_mom as em  # noqa: E402
from chroma_condition import joint_moments  # noqa: E402
from compare_latents import SLOTS, Encoders, aggregated, cache_train, detection  # noqa: E402
from consolidate import file_sha256  # noqa: E402
from plot_training_curves import plot_run  # noqa: E402
from shs100k_meta import DEFAULT_DATA_ROOT  # noqa: E402
from src.config import NsfConfig, TrainConfig, config_from_dict  # noqa: E402
from src.data.pooled_cache import PooledCache  # noqa: E402
from src.models.style_flow import StyleFlow  # noqa: E402
from src.training import make_scheduler, pick_device  # noqa: E402


def load_style_flow(
    path: Path, device: torch.device
) -> tuple[StyleFlow, TrainConfig, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if checkpoint.get("kind") != "style_flow":
        raise SystemExit(f"{path} is not a train_style_flow.py checkpoint")
    config = config_from_dict(checkpoint["config"])
    model = StyleFlow(checkpoint["features"], config.flow.style, checkpoint["noise"])
    model.load_state_dict(checkpoint["model"])
    model.requires_grad_(False)
    return model.to(device).eval(), config, checkpoint


def style_tokens(cache: PooledCache, first: int, count: int, device) -> torch.Tensor:
    """(n, count, token_dim) fp16 on the device: token slots [first, first + count)."""
    parts = [torch.from_numpy(np.array(a[:, first : first + count])) for a in cache.arrays]
    return torch.cat(parts).to(device)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--encoder-checkpoint", type=Path, required=True)
    parser.add_argument("--train-cache", type=Path, required=True,
                        help="this encoder's tokens; built here if incomplete")
    parser.add_argument("--eval-cache", type=Path, required=True,
                        help="{compare_latents.py --cache}/eval, with this encoder")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/style-flow-d70"))
    parser.add_argument("--log-dir", type=Path, default=None)
    # tokens
    parser.add_argument("--train-split", default="train_w100")
    parser.add_argument("--windows-per-track", type=int, default=4)
    parser.add_argument("--max-tracks", type=int, default=0, help="0 = every track")
    parser.add_argument("--window-seconds", type=float, default=20.0)
    parser.add_argument("--shard-size", type=int, default=4096)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--batch", type=int, default=8, help="windows per encoder call")
    # flow
    parser.add_argument("--transforms", type=int, default=6)
    parser.add_argument("--hidden", type=int, nargs="+", default=[256, 256])
    parser.add_argument("--noise", type=float, default=0.01,
                        help="variance, in standardized units; also the Gaussian's shrinkage")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--fpr", type=float, default=0.05)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    history_path = args.checkpoint_dir / "history.jsonl"
    if history_path.exists():
        raise SystemExit(f"{args.checkpoint_dir} holds another run; pass --checkpoint-dir")

    # ---------------- the evaluation songs, and whose tokens they are ----------------
    sha = file_sha256(args.encoder_checkpoint)
    evaluation = PooledCache(args.eval_cache)
    owner = next((who for who in ("new", "old")
                  if evaluation.meta.get(f"{who}_sha256") == sha), None)
    if owner is None:
        raise SystemExit(f"{args.eval_cache} was not built with {args.encoder_checkpoint}")
    if evaluation.meta["window_seconds"] != args.window_seconds:
        raise SystemExit(f"{args.eval_cache} holds windows of another length")
    if evaluation.meta["human_split"] == "test50":
        raise SystemExit("test50 is scored once, after training")
    generators = evaluation.meta["generators"]
    eval_rows = evaluation.rows()

    # ---------------- training tokens ----------------
    loaded: list[Encoders] = []

    def encoders() -> Encoders:
        if not loaded:
            loaded.append(Encoders([args.encoder_checkpoint], device))
        return loaded[0]

    cache_train(args.train_cache, args, encoders, {
        "encoder_sha256": sha, "window_seconds": args.window_seconds,
        "slots": [["content"], ["style"]],
    })
    loaded.clear()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    cache = PooledCache(args.train_cache)
    n_tokens = cache.n_layers // 2  # a row is the content tokens, then the style tokens
    train = style_tokens(cache, n_tokens, n_tokens, device)
    test = style_tokens(evaluation, SLOTS.index((owner, "style")) * n_tokens, n_tokens, device)
    human = torch.tensor([r["source"] == em.HUMAN for r in eval_rows], device=device)
    val = test[human]
    probe = torch.from_numpy(np.random.default_rng(args.seed + 1).choice(
        len(train), min(len(val), len(train)), replace=False)).to(device)
    features = n_tokens * train.shape[-1]
    print(f"{len(train)} training windows; {len(val)} {evaluation.meta['human_split']} windows; "
          f"generators {', '.join(generators)}")

    # ---------------- model ----------------
    checkpoint = torch.load(args.encoder_checkpoint, map_location="cpu", weights_only=False)
    config = config_from_dict(checkpoint["config"])
    del checkpoint
    config.flow.style = NsfConfig(n_transforms=args.transforms,
                                  hidden_features=tuple(args.hidden))
    config.data.train_split = args.train_split
    config.data.val_split = evaluation.meta["human_split"]
    config.data.window_seconds = args.window_seconds
    config.data.batch_tracks = args.batch  # evaluate_mom.py's default batch; run D's is 0
    config.epochs, config.optim.lr, config.seed = args.epochs, args.lr, args.seed

    model = StyleFlow(features, config.flow.style, args.noise).to(device)
    model.set_moments(*joint_moments([train.flatten(1)]))
    parameters = list(model.flow.parameters())
    print(f"flow over {features} features: {sum(p.numel() for p in parameters) / 1e6:.1f}M "
          f"parameters, {args.transforms} steps, conditioner {args.hidden}")
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0.0)
    steps_per_epoch = len(train) // args.batch_size
    if steps_per_epoch == 0:
        raise SystemExit("fewer training windows than one batch")
    total_steps = steps_per_epoch * args.epochs
    scheduler = make_scheduler(optimizer, config, total_steps)

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(args.log_dir or Path("runs") / args.checkpoint_dir.name))

    @torch.no_grad()
    def nll(tokens: torch.Tensor) -> dict[str, float]:
        """Nats per dimension, with the same noise every epoch."""
        generator = torch.Generator(device=device).manual_seed(args.seed)
        sums = {"flow": 0.0, "gaussian": 0.0}
        for chunk in tokens.split(512):
            noise = torch.randn(len(chunk), features, device=device, generator=generator)
            for name, value in model.log_probs(chunk.float(), noise).items():
                sums[name] -= float(value.double().sum())
        return {name: value / len(tokens) / features for name, value in sums.items()}

    @torch.no_grad()
    def auroc() -> dict[str, float]:
        terms = [model.log_probs(chunk.float()) for chunk in test.split(512)]
        out: dict[str, float] = {}
        for view in ("flow", "gaussian"):
            scores = torch.cat([t[view] for t in terms]).double().cpu().numpy()
            table = emp.song_scores(eval_rows, scores, set())
            for how, suffix in (("mean", ""), ("min", "_min")):
                found = detection(aggregated(table, how), generators, args.fpr)
                for name in (*generators, "all"):
                    out[f"metrics/auroc/{name}/{view}{suffix}"] = found[name]
                out[f"metrics/flagged/{view}{suffix}"] = found["flagged"]
        return out

    best = float("inf")

    def end_of_epoch(epoch: int, step: int) -> None:
        nonlocal best
        model.eval()
        on_train, on_val = nll(train[probe]), nll(val)
        record = {
            "epoch": epoch, "step": step,
            "train/nll": on_train["flow"], "val/nll": on_val["flow"],
            "train/nll_gaussian": on_train["gaussian"], "val/nll_gaussian": on_val["gaussian"],
            "metrics/human_split": evaluation.meta["human_split"], **auroc(),
        }
        model.train()
        with open(history_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        for name, value in record.items():
            if "/" in name and isinstance(value, float):
                writer.add_scalar(name, value, step)
        state = {
            "kind": "style_flow", "model": model.state_dict(), "features": features,
            "noise": args.noise, "config": config.to_dict(),
            "encoder_checkpoint": str(args.encoder_checkpoint), "encoder_sha256": sha,
            "epoch": epoch, "step": step, "val_nll": on_val["flow"],
        }
        torch.save(state, args.checkpoint_dir / "style_flow_last.pt")
        is_best = on_val["flow"] < best
        if is_best:
            best = on_val["flow"]
            torch.save(state, args.checkpoint_dir / "style_flow_best.pt")
        per_generator = "  ".join(f"{g} {record[f'metrics/auroc/{g}/flow']:.3f}"
                                  for g in generators)
        print(f"  epoch {epoch}: nll/dim train {on_train['flow']:.4f}  val {on_val['flow']:.4f} "
              f"(gaussian {on_val['gaussian']:.4f}){'  best' if is_best else ''}\n"
              f"    AUROC, song = mean: {record['metrics/auroc/all/flow']:.3f} "
              f"(gaussian {record['metrics/auroc/all/gaussian']:.3f})  {per_generator}")
        if epoch:
            plot_run(args.checkpoint_dir)

    # ---------------- training ----------------
    end_of_epoch(0, 0)
    order_rng = torch.Generator().manual_seed(args.seed)
    step = 0
    for epoch in range(1, args.epochs + 1):
        started, total = time.time(), torch.zeros((), device=device)
        order = torch.randperm(len(train), generator=order_rng).to(device)
        for i in range(steps_per_epoch):
            tokens = train[order[i * args.batch_size : (i + 1) * args.batch_size]].float()
            noise = torch.randn(len(tokens), features, device=device)
            loss = -model.flow_log_prob(model.whiten(tokens, noise)).mean() / features
            if not torch.isfinite(loss):
                raise SystemExit(f"non-finite loss at step {step}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, config.optim.grad_clip)
            optimizer.step()
            scheduler.step()
            step += 1
            total += loss.detach()
            if step % args.log_every == 0:
                writer.add_scalar("train/loss", float(loss.detach()), step)
                print(f"epoch {epoch} step {step}/{total_steps}  nll/dim {float(loss.detach()):.4f}")
        print(f"epoch {epoch}: mean training nll/dim {float(total) / steps_per_epoch:.4f}, "
              f"{time.time() - started:.0f}s")
        end_of_epoch(epoch, step)
    writer.close()
    print(f"done; best val nll/dim {best:.4f}: {args.checkpoint_dir / 'style_flow_best.pt'}")


if __name__ == "__main__":
    main()
