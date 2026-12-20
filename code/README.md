# Rank confidence sequences

Anytime-valid rank sets for leaderboards. For every model, a set of ranks that contains its true rank, for all
models at once and at every look, with probability at least 1 − α, in finite samples. You can check the
leaderboard as often as you like while the evaluation runs, and stop each model's evaluation once its question
is answered.

## Install

```bash
cd code
pip install .
```

Python 3.10 or later, with NumPy and SciPy. The package imports as `rcs`.

## Python

```python
import numpy as np
from rcs import RankConfidenceSequence

# scores: items x models, values in [0, 1]
rng = np.random.default_rng(0)
order = rng.permutation(len(scores))  # random order, drawn in advance
seq = RankConfidenceSequence(scores.shape[1], alpha=0.05,
                             population_size=len(scores))
for t in order:
    seq.observe(np.where(seq.active, scores[t], np.nan))
    rep = seq.report()               # look at any time
    settled = rep.top_k(3) != 0      # top-3 status certified
    for j in np.flatnonzero(settled & seq.active):
        seq.retire(int(j))           # stop evaluating model j

print(rep.lower, rep.upper, rep.tier)
```

`population_size=N` ranks the models on exactly these N items, which must then be fed in a uniformly random order
drawn before the evaluation. Leave it out to treat the items as a sample from a larger pool.

## Optional exact solver

Pass `method="fast-ilp"` to `RankConfidenceSequence` or add `--method fast-ilp` to the CLI.
This screens entire sets of comparisons, checks candidate weak orders at every requested look
and delegates remaining queries to the existing integer program. It targets the same uniform
comparisons as `ilp`. The `auto` rules and all defaults are unchanged.

As with `ilp`, numerical boundary cases can be left uncertified. Inspect
`seq.certifier.uncertain` for these and `seq.certifier.n_fallback` for the cumulative count of
queries sent to the fallback. If `rep.failed` is true, do not interpret the result as a ranking.
The cost remains exponential in the worst case. See [FILTER.md](FILTER.md) for scope and proofs.

## Command line

The `rcs` command prints a certified leaderboard from a table of every model's score on each item (CSV, TSV,
text, Markdown or Excel) or from the per-sample logs of lm-evaluation-harness (`--log_samples`), HELM or Inspect:

```bash
rcs scores.csv --k 3                                  # is each model in the top 3?
rcs results.xlsx --alpha 0.01 --setting fixed --csv leaderboard.csv
rcs lm_eval_output/ --metric acc_norm --task gsm8k
```

The items are replayed in a random order drawn from `--seed`, and each model stops being evaluated once its
top-k status is certified (`--no-stop` evaluates every model on every item). `rcs --help` lists the options.

## Notebook

`notebooks/quickstart.ipynb`: upload your scores, certify and plot.

## Licence

MIT.
