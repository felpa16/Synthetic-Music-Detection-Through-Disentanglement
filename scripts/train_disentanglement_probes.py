#!/usr/bin/env python3
"""Small heads on frozen representations: is content in the content code, style in the style code?

Reads cache_probe_tokens.py's cache. Tasks (experiments.md section 25):

  performer       which cover factory plays (12 at most), split by work. Style
                  should solve it; content should be near chance, because every
                  performer plays the same works.
  song            which of ten held-out songs is played, split by performer: the
                  mirror image of performer. Content should solve it. Style
                  should fall well below the untrained encoder, towards
                  timbre; chance is too strict, because songs have usual genres.
  mode2           ionian vs aeolian, split by artist. Content should solve it.
  mode4           the same with dorian and mixolydian.
  mode_residual   ionian vs aeolian inside one recording: each code minus its
                  recording's centre, with as many windows of each mode, so
                  performer, mix and instruments cancel. Split by artist. Style
                  should be at chance here even though style and mode are
                  dependent across songs.

On mode2 and mode4 a style code above chance is NOT by itself leakage: style and
mode are dependent. Compare it with the timbre row; mode_residual is the test.

Each representation gets a linear head (multinomial logistic regression, L2
chosen on validation) and an MLP with one hidden layer. "Blind" requires both to
fail. Cross-validation over groups (works, performers or artists): each fold is tested once,
the next one is the validation fold, the rest train. Windows of one recording
are scored together by summing their log-probabilities.

Score: balanced accuracy, the mean over classes of the share recognised; chance
is 1 / classes. Intervals: 95 % bootstrap over groups; differences are paired.
"shuffled" is the linear head trained on permuted labels: it should sit at
chance, and anything above that is a fault of the protocol.

    python scripts/train_disentanglement_probes.py --cache $CACHE/disentanglement
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR.parent))

from src.training import pick_device  # noqa: E402

TASKS = ("performer", "song", "mode2", "mode4", "mode_residual")
L2 = (10.0, 1.0, 0.1, 0.01, 0.001)  # strong to weak, each warm-started from the last


@dataclass
class Task:
    name: str
    rows: np.ndarray  # rows of the cached set used here
    y: np.ndarray  # class of each row
    group: np.ndarray  # work, performer or artist: never split between folds
    unit: np.ndarray  # recording or segment: scored as one
    classes: list[str]
    centre: np.ndarray | None = None  # recording to centre on, mode_residual only


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------


def load_set(root: Path) -> tuple[dict[str, np.ndarray], list[dict]]:
    paths = sorted(root.glob("shard_*.jsonl"))
    if not paths:
        return {}, []
    shards = [np.load(p.with_suffix(".npz")) for p in paths]
    arrays = {k: np.concatenate([s[k] for s in shards]).astype(np.float32)
              for k in shards[0].files}
    rows = [json.loads(line) for p in paths
            for line in p.read_text(encoding="utf-8").splitlines()]
    return arrays, rows


def ids(values: list) -> np.ndarray:
    return np.unique(np.array([str(v) for v in values]), return_inverse=True)[1].reshape(-1)


def balanced_rows(rows: list[dict], keep: list[int], seed: int) -> list[int]:
    """The rows of equally many segments of each mode per recording; the rest are dropped.

    With unequal counts a residual's length says which mode is the rarer one in
    its recording, which an MLP can read.
    """
    units: dict[str, dict[str, set[str]]] = {}
    for i in keep:
        row = rows[i]
        units.setdefault(row["video"], {}).setdefault(row["mode"], set()).add(row["id"])
    rng = np.random.default_rng(seed)
    chosen: set[str] = set()
    for _, modes in sorted(units.items()):
        if len(modes) == 2:
            n = min(len(u) for u in modes.values())
            for _, members in sorted(modes.items()):
                chosen.update(rng.choice(sorted(members), n, replace=False).tolist())
    return [i for i in keep if rows[i]["id"] in chosen]


def make_task(name: str, rows: list[dict], min_recordings: int, seed: int) -> Task | None:
    if name == "performer":
        recordings = {r["id"]: r["performer"] for r in rows}
        counts = Counter(recordings.values())
        classes = sorted(p for p, n in counts.items() if n >= min_recordings)
        dropped = {p: n for p, n in counts.items() if n < min_recordings}
        if dropped:
            print(f"performer: left out, under {min_recordings} recordings: {dropped}")
        label, group = "performer", "work"
    elif name == "song":
        classes = sorted({r["song"] for r in rows})
        label, group = "song", "performer"
    else:
        classes = ["ionian", "aeolian"]
        if name == "mode4":
            classes += ["dorian", "mixolydian"]
        label, group = "mode", "artist"
    keep = [i for i, r in enumerate(rows) if r[label] in classes]
    if name == "mode_residual":
        keep = balanced_rows(rows, keep, seed)
    if len(classes) < 2 or not keep:
        return None
    used = [rows[i] for i in keep]
    return Task(
        name=name,
        rows=np.array(keep),
        y=np.array([classes.index(r[label]) for r in used]),
        group=ids([r[group] for r in used]),
        unit=ids([r["id"] for r in used]),
        classes=classes,
        centre=ids([r["video"] for r in used]) if name == "mode_residual" else None,
    )


def centred(x: np.ndarray, task: Task) -> np.ndarray:
    """Each row minus its recording's centre, the midpoint of its two modes' means."""
    out = np.empty_like(x)
    for recording in np.unique(task.centre):
        mask = task.centre == recording
        means = [x[mask & (task.y == c)].mean(0) for c in (0, 1)]
        out[mask] = x[mask] - (means[0] + means[1]) / 2
    return out


def make_folds(group: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Fold of each row; groups stay whole, the largest are placed first."""
    sizes = np.bincount(group)
    order = np.random.default_rng(seed).permutation(len(sizes))
    order = order[np.argsort(-sizes[order], kind="stable")]
    load, fold_of = np.zeros(k), np.zeros(len(sizes), dtype=int)
    for g in order:
        fold_of[g] = int(np.argmin(load))
        load[fold_of[g]] += sizes[g]
    return fold_of[group]


# --------------------------------------------------------------------------
# Heads
# --------------------------------------------------------------------------


def unit_predictions(logits: torch.Tensor, unit: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(units, their class), summing log-probabilities over each unit's windows."""
    units, inverse = np.unique(unit, return_inverse=True)
    logp = F.log_softmax(logits.float(), dim=1).cpu().numpy()
    total = np.zeros((len(units), logp.shape[1]))
    np.add.at(total, inverse.reshape(-1), logp)
    return units, total.argmax(1)


def balanced_accuracy(pred: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean([(pred[y == c] == c).mean() for c in np.unique(y)]))


class FoldData:
    """One fold's standardized tensors and the labels of its units."""

    def __init__(self, x: np.ndarray, y: np.ndarray, task: Task, fold: np.ndarray, test: int,
                 k: int, device: torch.device) -> None:
        validation = (test + 1) % k
        masks = {"test": fold == test, "val": fold == validation}
        masks["train"] = ~(masks["test"] | masks["val"])
        mean = x[masks["train"]].mean(0)
        std = x[masks["train"]].std(0).clip(1e-5)
        self.x = {s: torch.from_numpy((x[m] - mean) / std).float().to(device)
                  for s, m in masks.items()}
        self.y = {s: torch.from_numpy(y[m]).to(device) for s, m in masks.items()}
        self.unit = {s: task.unit[m] for s, m in masks.items()}
        self.label_of = dict(zip(task.unit.tolist(), y.tolist()))
        counts = np.bincount(y[masks["train"]], minlength=len(task.classes))
        self.weight = torch.tensor(counts.sum() / (len(counts) * counts.clip(1)),
                                   dtype=torch.float32, device=device)

    def validation_score(self, model: nn.Module) -> float:
        units, pred = self.predict(model, "val")
        return balanced_accuracy(pred, np.array([self.label_of[u] for u in units.tolist()]))

    @torch.no_grad()
    def predict(self, model: nn.Module, split: str) -> tuple[np.ndarray, np.ndarray]:
        model.eval()
        return unit_predictions(model(self.x[split]), self.unit[split])


def fit_linear(data: FoldData, n_classes: int) -> nn.Module:
    x, y = data.x["train"], data.y["train"]
    model = nn.Linear(x.shape[1], n_classes).to(x.device)
    nn.init.zeros_(model.weight)
    nn.init.zeros_(model.bias)
    best, best_score = None, -1.0
    for l2 in L2:
        optimizer = torch.optim.LBFGS(model.parameters(), max_iter=200, history_size=20,
                                      line_search_fn="strong_wolfe")

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            loss = F.cross_entropy(model(x), y, weight=data.weight)
            loss = loss + 0.5 * l2 * model.weight.square().sum()
            loss.backward()
            return loss

        optimizer.step(closure)
        score = data.validation_score(model)
        if score > best_score:  # ties keep the stronger penalty
            best, best_score = copy.deepcopy(model), score
    return best


def fit_mlp(data: FoldData, n_classes: int, args: argparse.Namespace) -> nn.Module:
    x, y = data.x["train"], data.y["train"]
    torch.manual_seed(args.seed)
    model = nn.Sequential(nn.Linear(x.shape[1], args.hidden), nn.GELU(), nn.Dropout(0.5),
                          nn.Linear(args.hidden, n_classes)).to(x.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.1)
    best, best_score, waited = copy.deepcopy(model), -1.0, 0
    for _ in range(args.epochs):
        model.train()
        for index in torch.randperm(len(x), device=x.device).split(256):
            optimizer.zero_grad()
            F.cross_entropy(model(x[index]), y[index], weight=data.weight).backward()
            optimizer.step()
        score = data.validation_score(model)
        if score > best_score:
            best, best_score, waited = copy.deepcopy(model), score, 0
        else:
            waited += 1
            if waited >= args.patience:
                break
    return best


def cross_validate(x: np.ndarray, y: np.ndarray, task: Task, fold: np.ndarray, head: str,
                   args: argparse.Namespace, device: torch.device) -> np.ndarray:
    """Predicted class of every unit, each from the fold that held it out."""
    out = np.full(task.unit.max() + 1, -1)
    for test in range(args.folds):
        data = FoldData(x, y, task, fold, test, args.folds, device)
        model = (fit_linear(data, len(task.classes)) if head == "linear"
                 else fit_mlp(data, len(task.classes), args))
        units, pred = data.predict(model, "test")
        out[units] = pred
    return out


# --------------------------------------------------------------------------
# Scores
# --------------------------------------------------------------------------


class Scorer:
    """Balanced accuracy with bootstrap replicates shared by every representation of a task."""

    def __init__(self, task: Task, n_boot: int, seed: int) -> None:
        first = np.unique(task.unit, return_index=True)[1]
        self.y, self.group = task.y[first], task.group[first]
        self.shape = (int(self.group.max()) + 1, len(task.classes))
        n = self.shape[0]
        self.draws = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=n_boot)
        self.total = self.count(np.ones(len(self.y)))

    def count(self, values: np.ndarray) -> np.ndarray:
        out = np.zeros(self.shape)
        np.add.at(out, (self.group, self.y), values)
        return out

    def __call__(self, pred: np.ndarray, y: np.ndarray | None = None
                 ) -> tuple[float, np.ndarray]:
        if y is not None:  # permuted labels have their own totals
            return balanced_accuracy(pred, y), np.empty(0)
        correct = self.count(pred == self.y)
        with np.errstate(invalid="ignore"):
            replicates = np.nanmean((self.draws @ correct) / (self.draws @ self.total), axis=1)
        return float((correct.sum(0) / self.total.sum(0)).mean()), replicates


def interval(replicates: np.ndarray) -> list[float]:
    return np.percentile(replicates, [2.5, 97.5]).tolist()


def shown(value: float, bounds: list[float], sign: str = "") -> str:
    return f"{value:{sign}.3f} [{bounds[0]:{sign}.3f}, {bounds[1]:{sign}.3f}]"


def run_task(task: Task, arrays: dict[str, np.ndarray], args: argparse.Namespace,
             device: torch.device) -> dict:
    fold = make_folds(task.group, args.folds, args.seed)
    scorer = Scorer(task, args.bootstrap, args.seed)
    chance = 1 / len(task.classes)
    counts = np.bincount(scorer.y, minlength=len(task.classes))
    print(f"\n=== {task.name}: {len(scorer.y)} units ({len(task.rows)} windows), "
          f"{scorer.shape[0]} groups, chance {chance:.3f}")
    print("    " + ", ".join(f"{c} {n}" for c, n in zip(task.classes, counts)))
    print(f"{'representation':28s} {'linear':>22s} {'MLP':>22s} {'shuffled':>9s}")

    permuted_units = np.random.default_rng(args.seed + 1).permutation(scorer.y)
    results, replicates = {}, {}
    for name, array in arrays.items():
        x = array[task.rows]
        if task.centre is not None:
            x = centred(x, task)
        entry: dict = {}
        for head in ("linear", "mlp"):
            pred = cross_validate(x, task.y, task, fold, head, args, device)
            score, samples = scorer(pred)
            confusion = np.zeros((len(task.classes),) * 2, dtype=int)
            np.add.at(confusion, (scorer.y, pred), 1)
            entry[head] = {"balanced_accuracy": score, "ci95": interval(samples),
                           "confusion": confusion.tolist()}
            replicates[name, head] = samples
        text = "-"
        if not args.no_control:
            pred = cross_validate(x, permuted_units[task.unit], task, fold, "linear", args, device)
            entry["shuffled"] = scorer(pred, permuted_units)[0]
            text = f"{entry['shuffled']:.3f}"
        results[name] = entry
        cells = [shown(entry[h]["balanced_accuracy"], entry[h]["ci95"]) for h in ("linear", "mlp")]
        print(f"{name:28s} {cells[0]:>22s} {cells[1]:>22s} {text:>9s}")

    # the branch that should win minus the other one, on the same resampled groups
    win, lose = ("style", "content") if task.name == "performer" else ("content", "style")
    differences = {}
    print(f"{win} - {lose} (paired)")
    for encoder in sorted({n.split("/")[0] for n in arrays if n.endswith("/content")}):
        for head in ("linear", "mlp"):
            a, b = f"{encoder}/{win}", f"{encoder}/{lose}"
            value = (results[a][head]["balanced_accuracy"]
                     - results[b][head]["balanced_accuracy"])
            bounds = interval(replicates[a, head] - replicates[b, head])
            differences[f"{encoder} {head}"] = {"value": value, "ci95": bounds}
            print(f"  {encoder:18s} {head:7s} {shown(value, bounds, '+')}")
    return {"classes": task.classes, "units_per_class": counts.tolist(),
            "groups": scorer.shape[0], "chance": chance, "results": results,
            f"{win} - {lose}": differences}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--out", type=Path, help="default: {cache}/probes.json")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--min-recordings", type=int, default=10,
                        help="leave out performers with fewer recordings")
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--no-control", action="store_true", help="skip the shuffled labels")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    if args.folds < 3:
        raise SystemExit("--folds must be at least 3: train, validation and test")

    device = pick_device(args.device)
    out = args.out or args.cache / "probes.json"
    report = {"settings": {k: str(v) if isinstance(v, Path) else v
                           for k, v in vars(args).items()}, "tasks": {}}
    for set_name, names in (("factory", ("performer",)), ("songs", ("song",)),
                            ("hooktheory", TASKS[2:])):
        wanted = [n for n in names if n in args.tasks]
        if not wanted:
            continue
        arrays, rows = load_set(args.cache / set_name)
        for name in wanted:
            task = make_task(name, rows, args.min_recordings, args.seed)
            if task is None:
                print(f"\n=== {name}: no data in {args.cache / set_name}, skipped")
                continue
            if len(np.unique(task.group)) < args.folds:
                print(f"\n=== {name}: fewer groups than folds, skipped")
                continue
            report["tasks"][name] = run_task(task, arrays, args, device)
            out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    if not report["tasks"]:
        raise SystemExit("nothing to score")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
