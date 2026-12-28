#!/usr/bin/env python3
"""One encoder checkpoint from two runs: content branch of one, style of the other.

The two branches of DisentanglementModel share no weights (unless
encoder.share_encoder is on), so they can be recombined. The output has the
layout of a train.py checkpoint, so train_flow.py, evaluate_mom.py and
evaluate_encoder.py read it unchanged.

The decoder comes from the content run and was never trained on this
combination: the flow drops it, but reconstruction, swap and cycle losses of a
merged checkpoint mean nothing. Do not resume encoder training from it.

Example:
    python scripts/merge_encoders.py --content checkpoints/mqa-w100/best.pt \\
        --style checkpoints/d-strict70/best.pt \\
        --out checkpoints/mix-mqa-d70/best.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR.parent))

from src.config import config_from_dict  # noqa: E402
from src.models import DisentanglementModel  # noqa: E402

BRANCH_MODULES = ("mix", "encoder", "bottleneck")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--content", type=Path, required=True)
    parser.add_argument("--style", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} already exists")

    content = torch.load(args.content, map_location="cpu", weights_only=False)
    style = torch.load(args.style, map_location="cpu", weights_only=False)
    config, other = config_from_dict(content["config"]), config_from_dict(style["config"])
    for part in ("mert", "encoder", "bottleneck"):
        if getattr(config, part) != getattr(other, part):
            raise SystemExit(f"the two runs have different {part} settings")
    if config.data.window_seconds != other.data.window_seconds:
        raise SystemExit("the two runs have different window lengths")
    if config.encoder.share_encoder:
        raise SystemExit("share_encoder is on: the branches are one network")

    merged = {
        key: style["model"][key] if key.startswith("style_") else value
        for key, value in content["model"].items()
    }
    for branch in ("content", "style"):
        for module in BRANCH_MODULES:
            if not any(k.startswith(f"{branch}_{module}.") for k in merged):
                raise SystemExit(f"no {branch}_{module} weights in the checkpoints")
    DisentanglementModel(config).load_state_dict(merged)  # strict: every key fits

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": content["config"],
            "model": merged,
            "step": content["step"],
            "merged_from": {
                "content": str(args.content), "content_step": content["step"],
                "style": str(args.style), "style_step": style["step"],
            },
        },
        args.out,
    )
    print(f"content: {args.content} (step {content['step']})")
    print(f"style:   {args.style} (step {style['step']})")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
