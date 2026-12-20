"""``rcs``: a certified leaderboard from a score table or evaluation logs, in one command.

    rcs scores.csv --k 3
    rcs results.xlsx --alpha 0.01 --setting fixed
    rcs lm_eval_output/ --metric acc_norm --task gsm8k --json report.json

The input is a table of every model's score on each item (CSV, TSV, text, Markdown or Excel), or
the per-sample logs of lm-evaluation-harness, HELM or Inspect. The items are replayed in a random
order drawn from ``--seed`` and the report is updated every ``--every`` of the items. By default
each model stops being evaluated once its top-k status is certified (``--no-stop`` evaluates every
model on every item). The printed leaderboard holds, with probability at least 1 - alpha, for all
models at once and at every look.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass

import numpy as np

from .inputs import Scores, load
from .report import top_k_status
from .sequence import RankConfidenceSequence
from .weak_orders import MAX_MODELS_EXACT

METHODS = ("auto", "exact", "shortcut", "bonferroni", "ilp", "fast-ilp")


@dataclass
class Result:
    names: list[str]
    mean: np.ndarray          # mean score over the items each model was evaluated on
    lower: np.ndarray
    upper: np.ndarray
    tier: np.ndarray | None
    status: np.ndarray        # +1 in the top k, -1 outside, 0 open
    stopped_at: np.ndarray    # item count at which a model stopped, -1 if still evaluated
    items_seen: int
    n_items: int
    evaluations: int
    certified: int
    failed: bool
    settings: dict

    @property
    def order(self) -> list[int]:
        tier = self.tier if self.tier is not None else np.ones(len(self.names), dtype=int)
        return sorted(range(len(self.names)), key=lambda j: (tier[j], -self.mean[j], j))


def certify(x: np.ndarray, *, k: int = 3, alpha: float = 0.05, setting: str = "sample", every: float = 0.01,
            seed: int = 1, shuffle: bool = True, stop: bool = True, method: str = "auto") -> Result:
    """Replay the items in a random order and return the report at the last look."""
    x = np.asarray(x, dtype=float)
    n, m = x.shape
    if m < 2:
        raise ValueError("Need at least two models.")
    if setting not in ("sample", "fixed"):
        raise ValueError("setting must be 'sample' or 'fixed'")
    if method == "auto":
        method = "exact" if m <= min(7, MAX_MODELS_EXACT) else "shortcut"
    k = min(k, m - 1) if m > 1 else k
    order = np.random.default_rng(seed).permutation(n) if shuffle else np.arange(n)
    step = 1 if every >= 1 else max(1, int(round(every * n)))
    seq = RankConfidenceSequence(m, alpha, population_size=n if setting == "fixed" else None, method=method, bet="mixture")
    total, count = np.zeros(m), np.zeros(m)
    stopped = np.full(m, -1)
    rep = seq.report()
    for t, i in enumerate(order, start=1):
        if stop and seq.active.sum() <= 1:
            break
        row = x[i]
        total[seq.active] += row[seq.active]
        count[seq.active] += 1
        seq.observe(np.where(seq.active, row, np.nan))
        if t % step == 0 or t == n:
            rep = seq.report()
            if stop:
                for j in np.flatnonzero((rep.top_k(k) != 0) & seq.active):
                    seq.retire(int(j))
                    stopped[j] = t
    rep = seq.report()
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(count > 0, total / np.maximum(count, 1), np.nan)
    return Result(names=[], mean=mean, lower=rep.lower, upper=rep.upper, tier=rep.tier,
                  status=top_k_status(rep.dominance, k), stopped_at=stopped, items_seen=seq.t, n_items=n,
                  evaluations=int(seq.evaluations), certified=int(rep.dominance.sum()), failed=bool(rep.failed),
                  settings={"k": k, "alpha": alpha, "setting": setting, "every": every, "seed": seed,
                            "shuffle": shuffle, "stop": stop, "method": method})


def summary(r: Result) -> str:
    m, n, k = len(r.names), r.n_items, r.settings["k"]
    pairs = m * (m - 1) // 2
    tin, tout = int((r.status == 1).sum()), int((r.status == -1).sum())
    tiers = int(r.tier.max()) if r.tier is not None else 1
    s = (f"{m} models, {n:,} items, alpha = {r.settings['alpha']}, "
         f"{'items treated as a sample' if r.settings['setting'] == 'sample' else 'ranks on these items'}.\n"
         f"After {r.items_seen:,} items: {r.certified:,} of {pairs:,} comparisons certified, {tiers} certified tiers. "
         f"Top {k}: {tin} in, {tout} out, {m - tin - tout} open.")
    if r.settings["stop"]:
        s += f" Evaluation used: {100 * r.evaluations / (m * n):.1f}% of a full run."
    if r.failed:
        s += "\nThe certified comparisons contradict each other: an error has occurred (probability at most alpha)."
    return s


def table_rows(r: Result) -> list[dict]:
    k = r.settings["k"]
    rows = []
    for pos, j in enumerate(r.order, start=1):
        rows.append({"position": pos, "model": r.names[j],
                     "tier": int(r.tier[j]) if r.tier is not None else None,
                     "score": None if np.isnan(r.mean[j]) else round(float(r.mean[j]), 6),
                     "rank_lower": int(r.lower[j]), "rank_upper": int(r.upper[j]),
                     f"top_{k}": {1: "in", -1: "out", 0: "open"}[int(r.status[j])],
                     "stopped_at_item": int(r.stopped_at[j]) if r.stopped_at[j] >= 0 else None})
    return rows


def format_table(r: Result, top: int | None = None) -> str:
    rows = table_rows(r)[:top] if top else table_rows(r)
    k = r.settings["k"]
    name_w = min(40, max(5, *(len(x["model"]) for x in rows)))
    head = f"{'#':>3}  {'tier':>4}  {'model':<{name_w}}  {'score':>6}  {'ranks':>7}  {'top ' + str(k):>6}  evaluation"
    lines = [head, "-" * len(head)]
    for x in rows:
        name = x["model"] if len(x["model"]) <= name_w else x["model"][: name_w - 1] + "…"
        ranks = str(x["rank_lower"]) if x["rank_lower"] == x["rank_upper"] else f"{x['rank_lower']}-{x['rank_upper']}"
        score = "" if x["score"] is None else f"{100 * x['score']:.1f}"
        stop = "evaluated to the end" if x["stopped_at_item"] is None else f"stopped at item {x['stopped_at_item']:,}"
        tier = "" if x["tier"] is None else x["tier"]
        lines.append(f"{x['position']:>3}  {tier:>4}  {name:<{name_w}}  {score:>6}  {ranks:>7}  {x[f'top_{k}']:>6}  {stop}")
    if top and top < len(r.names):
        lines.append(f"... {len(r.names) - top} more models (use --top 0 to show all)")
    return "\n".join(lines)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rcs", description="Certified leaderboard from per-item scores (rank confidence sequences).",
                                epilog="Example: rcs scores.csv --k 3")
    p.add_argument("paths", nargs="+", help="a table (CSV, TSV, TXT, Markdown, Excel) or evaluation logs (files or folders)")
    p.add_argument("--k", type=int, default=3, help="the question asked about each model: is it in the top k? (default 3)")
    p.add_argument("--alpha", type=float, default=0.05, help="error level (default 0.05)")
    p.add_argument("--setting", choices=("sample", "fixed"), default="sample",
                   help="sample: the items are a sample from a larger pool (default); fixed: ranks on these items")
    p.add_argument("--every", type=float, default=0.01, help="look after this fraction of the items (default 0.01); 1 = every item")
    p.add_argument("--seed", type=int, default=1, help="seed of the random item order (default 1); choose it before seeing results")
    p.add_argument("--keep-order", action="store_true", help="use the items in the order given instead of a random order")
    p.add_argument("--no-stop", action="store_true", help="evaluate every model on every item")
    p.add_argument("--method", choices=METHODS, default="auto",
                   help="certification: exact test up to 7 models, transitivity pooling beyond (auto); ilp and fast-ilp target the exact set for any size")
    p.add_argument("--sheet", help="Excel sheet to read (default: the first that holds scores)")
    p.add_argument("--transpose", action="store_true", help="the table has models as rows and items as columns")
    p.add_argument("--metric", help="metric to use from evaluation logs (default: the most widely available)")
    p.add_argument("--task", help="task to use from evaluation logs (default: all tasks pooled)")
    p.add_argument("--top", type=int, default=50, help="print at most this many models (default 50; 0 = all)")
    p.add_argument("--csv", metavar="FILE", help="also write the leaderboard as CSV")
    p.add_argument("--json", metavar="FILE", help="also write the leaderboard and settings as JSON")
    return p


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    try:
        scores: Scores = load(a.paths, sheet=a.sheet, transpose=a.transpose, metric=a.metric, task=a.task)
        if a.method == "exact" and scores.x.shape[1] > MAX_MODELS_EXACT:
            raise ValueError(f"The exact test enumerates orderings for up to {MAX_MODELS_EXACT} models; use --method ilp.")
        r = certify(scores.x, k=a.k, alpha=a.alpha, setting=a.setting, every=a.every, seed=a.seed,
                    shuffle=not a.keep_order, stop=not a.no_stop, method=a.method)
    except ValueError as e:
        print(f"rcs: {e}", file=sys.stderr)
        return 2
    r.names = scores.names
    print(f"Read {scores.x.shape[0]:,} items and {scores.x.shape[1]} models ({'; '.join(scores.notes)}).")
    print(summary(r))
    print()
    print(format_table(r, None if a.top == 0 else a.top))
    rows = table_rows(r)
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"settings": r.settings, "items": r.n_items, "items_seen": r.items_seen,
                       "evaluation_used": r.evaluations / (len(r.names) * r.n_items),
                       "certified_comparisons": r.certified, "failed": r.failed, "leaderboard": rows}, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
