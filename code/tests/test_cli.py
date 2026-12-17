"""The rcs command and its readers: every input format, and the same report as the library."""

from __future__ import annotations

import json
import zipfile

import numpy as np
import pytest

from rcs import RankConfidenceSequence
from rcs.cli import certify, main
from rcs.inputs import load, read_logs, logs_to_scores

RNG = np.random.default_rng(0)
ACC = np.array([0.85, 0.7, 0.55, 0.4])
X = (RNG.random((400, 4)) < ACC).astype(float)
NAMES = ["alpha", "beta", "gamma", "delta"]


def write_wide(path, sep=","):
    lines = [sep.join(["item"] + NAMES)] + [sep.join([f"q{i}"] + [str(int(v)) for v in row]) for i, row in enumerate(X)]
    path.write_text("\n".join(lines) + "\n")


def test_wide_csv_tsv_markdown_and_long(tmp_path):
    write_wide(tmp_path / "a.csv")
    write_wide(tmp_path / "a.tsv", "\t")
    md = ["| item | " + " | ".join(NAMES) + " |", "|---" * 5 + "|"] + [f"| q{i} | " + " | ".join(str(int(v)) for v in r) + " |" for i, r in enumerate(X)]
    (tmp_path / "a.md").write_text("Results\n\n" + "\n".join(md) + "\n")
    (tmp_path / "long.csv").write_text("model,item,score\n" + "".join(f"{n},q{i},{int(X[i, j])}\n" for i in range(len(X)) for j, n in enumerate(NAMES)))
    for f in ("a.csv", "a.tsv", "a.md", "long.csv"):
        s = load([tmp_path / f])
        assert s.names == NAMES and np.array_equal(s.x, X), f


def test_models_as_rows_and_averages_table(tmp_path):
    (tmp_path / "rows.csv").write_text("model," + ",".join(f"q{i}" for i in range(len(X))) + "\n" +
                                       "".join(n + "," + ",".join(str(int(v)) for v in X[:, j]) + "\n" for j, n in enumerate(NAMES)))
    s = load([tmp_path / "rows.csv"])
    assert s.names == NAMES and np.array_equal(s.x, X) and "read models as rows" in s.notes
    (tmp_path / "avg.csv").write_text("model,MMLU,GSM8K\na,0.8,0.7\nb,0.82,0.75\n")
    with pytest.raises(ValueError, match="benchmark averages"):
        load([tmp_path / "avg.csv"])


def test_xlsx(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    wb = openpyxl.Workbook()
    wb.active.title = "notes"
    wb.active.append(["not scores"])
    ws = wb.create_sheet("scores")
    ws.append(["item"] + NAMES)
    for i, row in enumerate(X):
        ws.append([f"q{i}"] + [bool(v) if j == 0 else int(v) for j, v in enumerate(row)])
    wb.save(tmp_path / "a.xlsx")
    s = load([tmp_path / "a.xlsx"])
    assert s.names == NAMES and np.array_equal(s.x, X) and "Excel sheet 'scores'" in s.notes[0]


def test_logs_lm_eval_helm_inspect(tmp_path):
    lm = tmp_path / "lm"
    for j, n in enumerate(NAMES[:2]):
        d = lm / f"org__{n}"
        d.mkdir(parents=True)
        rows = [{"doc_id": i, "metrics": ["exact_match"], "exact_match": float(X[i, j]), "filter": "strict-match"} for i in range(len(X))]
        (d / "samples_gsm8k_2025-01-02T10-00-00.000000.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
        old = [dict(r, exact_match=1.0) for r in rows]  # an older run of the same task is ignored
        (d / "samples_gsm8k_2024-01-02T10-00-00.000000.jsonl").write_text("\n".join(json.dumps(r) for r in old))
    s = load([lm])
    assert s.names == ["org/alpha", "org/beta"] and np.array_equal(s.x, X[:, :2])
    helm = tmp_path / "helm"
    for j, n in enumerate(NAMES[:3]):
        d = helm / f"gpqa:subset=main,model=org_{n}"
        d.mkdir(parents=True)
        stats = [{"instance_id": f"id{i}", "train_trial_index": 0, "stats": [
            {"name": {"name": "num_prompt_tokens", "split": "test"}, "mean": 200.0},
            {"name": {"name": "chain_of_thought_correctness", "split": "test"}, "mean": float(X[i, j])}]} for i in range(len(X))]
        (d / "per_instance_stats.json").write_text(json.dumps(stats))
        (d / "run_spec.json").write_text(json.dumps({"name": d.name, "adapter_spec": {"model": f"org/{n}"}}))
    s = load([helm])
    assert s.names == ["org/alpha", "org/beta", "org/gamma"] and np.array_equal(s.x, X[:, :3])
    ins = tmp_path / "inspect"
    ins.mkdir()
    for j, n in enumerate(NAMES):
        log = {"eval": {"model": n, "task": "quiz"}, "samples": [
            {"id": i, "epoch": 1, "scores": {"match": {"value": "C" if X[i, j] else "I"}}} for i in range(len(X))]}
        if j < 2:
            (ins / f"{n}.json").write_text(json.dumps(log))
        else:  # the zipped .eval format
            with zipfile.ZipFile(ins / f"{n}.eval", "w", zipfile.ZIP_DEFLATED) as z:
                z.writestr("header.json", json.dumps({"eval": log["eval"]}))
                for smp in log["samples"]:
                    z.writestr(f"samples/{smp['id']}_epoch_1.json", json.dumps(smp))
    logs = read_logs([ins])
    s = logs_to_scores(logs)
    cols = [NAMES.index(n) for n in s.names]  # models come in file order
    assert logs.kinds == ["Inspect"] and sorted(s.names) == sorted(NAMES) and np.array_equal(s.x, X[:, cols])


@pytest.mark.parametrize("setting", ["sample", "fixed"])
def test_certify_matches_the_library(setting):
    r = certify(X, k=1, alpha=0.05, setting=setting, every=0.05, seed=3, stop=False)
    seq = RankConfidenceSequence(4, 0.05, population_size=len(X) if setting == "fixed" else None, method="exact", bet="mixture")
    order = np.random.default_rng(3).permutation(len(X))
    for t, i in enumerate(order, start=1):
        seq.observe(X[i])
        if t % 20 == 0 or t == len(X):
            rep = seq.report()
    assert np.array_equal(r.lower, rep.lower) and np.array_equal(r.upper, rep.upper)
    assert r.lower[0] == 1 and r.upper[0] == 1  # the clearly best model is certified first


def test_main_end_to_end(tmp_path, capsys):
    write_wide(tmp_path / "a.csv")
    code = main([str(tmp_path / "a.csv"), "--k", "1", "--json", str(tmp_path / "r.json"), "--csv", str(tmp_path / "r.csv")])
    out = capsys.readouterr().out
    assert code == 0 and "alpha" in out and "Top 1:" in out
    rep = json.loads((tmp_path / "r.json").read_text())
    assert rep["leaderboard"][0]["model"] == "alpha" and rep["leaderboard"][0]["rank_upper"] == 1
    assert (tmp_path / "r.csv").read_text().startswith("position,model,tier")
    assert main([str(tmp_path / "missing.csv")]) == 2
