"""Read per-item scores from tables and evaluation logs (the same inputs as the project page's tool).

Tables: CSV, TSV, space-separated text, Markdown tables and Excel workbooks (.xlsx, read with the
standard library). Two layouts are accepted:

  * wide: one row per item and one column per model, with model names in the first row (models as
    rows also works, and a first column of item ids is ignored);
  * long: one row per (model, item), with columns named like model, item and score.

Evaluation logs: the per-sample files of lm-evaluation-harness (``samples_<task>_<time>.jsonl``,
written with ``--log_samples``), HELM run folders (``per_instance_stats.json`` with
``run_spec.json``) and Inspect logs (``.eval`` or ``.json``). Only items scored for every model are
kept. Scores must lie in [0, 1].
"""

from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from xml.etree import ElementTree

import numpy as np


@dataclass
class Scores:
    """Per-item scores: ``x`` has one row per item and one column per model."""

    x: np.ndarray
    names: list[str]
    notes: list[str] = field(default_factory=list)


_TRUE = re.compile(r"^(true|yes|correct|pass|passed)$", re.I)
_FALSE = re.compile(r"^(false|no|incorrect|fail|failed)$", re.I)


def to_number(s) -> float:
    s = str("" if s is None else s).strip()
    if _TRUE.match(s):
        return 1.0
    if _FALSE.match(s):
        return 0.0
    try:
        v = float(s)
    except ValueError:
        return float("nan")
    return v if np.isfinite(v) else float("nan")


# ------------------------------------------------------------------ tables
def cells_from_text(text: str) -> tuple[list[list[str]], str]:
    lines = [ln for ln in text.lstrip("﻿").splitlines() if ln.strip()]
    if sum(ln.strip().startswith("|") for ln in lines) >= 2:
        rows = [ln.strip().strip("|") for ln in lines if ln.strip().startswith("|")]
        rows = [r for r in rows if not re.fullmatch(r"\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*", r)]
        clean = lambda c: re.sub(r"^`(.*)`$", r"\1", re.sub(r"^\*\*(.*)\*\*$", r"\1", c.strip()))
        return [[clean(c) for c in r.split("|")] for r in rows], "Markdown table"
    lines = [ln for ln in lines if not ln.lstrip().startswith("#")]
    first = lines[0] if lines else ""
    if "\t" in first:
        delim, name = "\t", "tab-separated"
    elif "," in first:
        delim, name = ",", "comma-separated"
    elif ";" in first:
        delim, name = ";", "semicolon-separated"
    else:
        return [ln.split() for ln in lines], "space-separated text"
    return [[c.strip() for c in row] for row in csv.reader(io.StringIO("\n".join(lines)), delimiter=delim)], name + " text"


_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
       "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
       "p": "http://schemas.openxmlformats.org/package/2006/relationships"}


def xlsx_sheets(path: Path) -> list[tuple[str, list[list[str]]]]:
    """Every worksheet of an .xlsx workbook as (name, rows of cell text)."""
    try:
        z = zipfile.ZipFile(path)
    except zipfile.BadZipFile:
        raise ValueError(f"{path.name} is not an Excel workbook (.xlsx). Save old .xls files as .xlsx or CSV.")
    shared = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ElementTree.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", _NS):
            shared.append("".join(t.text or "" for t in si.iter(f"{{{_NS['m']}}}t")))
    rels = {}
    if "xl/_rels/workbook.xml.rels" in z.namelist():
        for r in ElementTree.fromstring(z.read("xl/_rels/workbook.xml.rels")).findall("p:Relationship", _NS):
            rels[r.get("Id")] = r.get("Target")
    out = []
    for sh in ElementTree.fromstring(z.read("xl/workbook.xml")).iter(f"{{{_NS['m']}}}sheet"):
        target = rels.get(sh.get(f"{{{_NS['r']}}}id"), "")
        target = target.lstrip("/") if target.startswith("/") else "xl/" + target.lstrip("./")
        if target not in z.namelist():
            continue
        rows: dict[int, dict[int, str]] = {}
        r_idx = -1
        for row in ElementTree.fromstring(z.read(target)).iter(f"{{{_NS['m']}}}row"):
            r_idx = int(row.get("r")) - 1 if row.get("r") else r_idx + 1
            c_idx = -1
            for c in row.findall("m:c", _NS):
                ref = c.get("r")
                if ref:
                    letters = re.match(r"[A-Z]+", ref).group(0)
                    c_idx = sum((ord(ch) - 64) * 26 ** k for k, ch in enumerate(reversed(letters))) - 1
                else:
                    c_idx += 1
                t, v = c.get("t"), c.find("m:v", _NS)
                if t == "s":
                    text = shared[int(v.text)] if v is not None else ""
                elif t == "inlineStr":
                    text = "".join(x.text or "" for x in c.iter(f"{{{_NS['m']}}}t"))
                elif t == "b":
                    text = "TRUE" if v is not None and v.text == "1" else "FALSE"
                else:
                    text = v.text if v is not None and v.text is not None else ""
                rows.setdefault(r_idx, {})[c_idx] = text
        dense = [rows[r] for r in sorted(rows) if any(str(s).strip() for s in rows[r].values())]
        width = max((max(r) + 1 for r in dense), default=0)
        out.append((sh.get("name") or "Sheet", [[r.get(i, "") for i in range(width)] for r in dense]))
    if not out:
        raise ValueError(f"{path.name} has no worksheets.")
    return out


_MODEL = re.compile(r"^(model|models|model[ _]?name|system|llm|name|agent|method)$", re.I)
_ITEM = re.compile(r"^(item|items|item[ _]?id|question|question[ _]?id|id|example|example[ _]?id|doc[ _]?id|sample|"
                   r"sample[ _]?id|prompt[ _]?id|instance|problem|problem[ _]?id|task[ _]?id|idx|index)$", re.I)
_SCORE = re.compile(r"^(score|scores|correct|is[ _]?correct|acc|accuracy|value|result|pass|passed|exact[ _]?match|em|"
                    r"reward|grade|label)$", re.I)
_GROUP = re.compile(r"^(task|benchmark|subject|dataset|split|category)$", re.I)


def to_scores(cells: list[list[str]], transpose: bool = False) -> Scores:
    cells = [[str(c).strip() for c in r] for r in cells if any(str(c).strip() for c in r)]
    if len(cells) < 2:
        raise ValueError("The table needs a header or at least two rows.")
    head, notes = cells[0], []
    find = lambda rx: next((i for i, h in enumerate(head) if rx.match(h)), -1)
    mc, ic, sc = find(_MODEL), find(_ITEM), find(_SCORE)
    if not transpose and len(head) >= 3 and min(mc, ic, sc) >= 0:
        gc = find(_GROUP)
        recs = []
        for i, r in enumerate(cells[1:]):
            if mc >= len(r) or ic >= len(r) or not r[mc] or r[ic] == "":
                raise ValueError(f"Row {i + 2} has no model or item.")
            v = to_number(r[sc] if sc < len(r) else "")
            if not 0 <= v <= 1:
                raise ValueError(f"Row {i + 2}: score {r[sc] if sc < len(r) else ''!r} is not between 0 and 1.")
            recs.append((r[mc], (r[gc] + " / " if gc >= 0 else "") + r[ic], v))
        return pivot(recs, ["long format: one row per model and item"], duplicates="error")
    rows = cells
    if not transpose and _MODEL.match(head[0]) and all(np.isnan(to_number(r[0])) for r in cells[1:]):
        transpose = True
        notes.append("read models as rows")
    if transpose:
        w = max(len(r) for r in rows)
        rows = [[r[c] if c < len(r) else "" for r in rows] for c in range(w)]
    names, body = None, rows
    if any(np.isnan(to_number(c)) for c in rows[0]):
        names, body = rows[0], rows[1:]
    id_col = any(np.isnan(to_number(r[0])) for r in body) or (
        names is not None and (names[0] in ("", "#") or _MODEL.match(names[0]) or _ITEM.match(names[0])))
    if id_col:
        body = [r[1:] for r in body]
        names = names[1:] if names is not None else None
    m = len(body[0]) if body else 0
    if m < 2:
        raise ValueError("Found only one column of scores. Use one column per model, or columns named model, item and score.")
    if len(body) < 10 and transpose:
        raise ValueError(f"Each model has only {len(body)} scores. This looks like a table of benchmark averages; "
                         "the method needs every model's score on each item.")
    names = names or [f"Model {j + 1}" for j in range(m)]
    if len(names) != m:
        raise ValueError(f"The header has {len(names)} model names but the rows have {m} scores.")
    x = np.empty((len(body), m))
    for i, r in enumerate(body):
        if len(r) != m:
            raise ValueError(f"Row {i + 1} of the data has {len(r)} values, expected {m}.")
        for j, c in enumerate(r):
            v = to_number(c)
            if not 0 <= v <= 1:
                raise ValueError(f"Item {i + 1}, model {names[j]!r}: {c!r} is not a score between 0 and 1.")
            x[i, j] = v
    return Scores(x, [n or f"Model {j + 1}" for j, n in enumerate(names)], notes)


def pivot(recs, notes, duplicates="average") -> Scores:
    """(model, item, score) records -> items x models, keeping items scored for every model."""
    models, items, acc = {}, {}, {}
    for model, item, v in recs:
        j = models.setdefault(model, len(models))
        i = items.setdefault(item, len(items))
        if (i, j) in acc and duplicates == "error":
            raise ValueError(f"Model {model!r} has two scores for item {item!r}.")
        s, n = acc.get((i, j), (0.0, 0))
        acc[(i, j)] = (s + v, n + 1)
    m = len(models)
    if m < 2:
        raise ValueError("Found only one model.")
    keep = [i for i in range(len(items)) if all((i, j) in acc for j in range(m))]
    if not keep:
        raise ValueError("No item has a score for every model.")
    x = np.array([[acc[(i, j)][0] / acc[(i, j)][1] for j in range(m)] for i in keep])
    notes = list(notes)
    if len(keep) < len(items):
        notes.append(f"kept the {len(keep)} items scored for every model, dropped {len(items) - len(keep)}")
    if any(n > 1 for _, n in acc.values()) and duplicates == "average":
        notes.append("repeated scores of an item (epochs) averaged")
    return Scores(x, list(models), notes)


def read_table(path: Path, sheet: str | None = None, transpose: bool = False) -> Scores:
    path = Path(path)
    if path.suffix.lower() == ".xls":
        raise ValueError("Old .xls workbooks cannot be read. Save the file as .xlsx or CSV.")
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        sheets = xlsx_sheets(path)
        if sheet is not None:
            chosen = [s for s in sheets if s[0] == sheet]
            if not chosen:
                raise ValueError(f"No sheet named {sheet!r}; the sheets are {[s[0] for s in sheets]}.")
            return _noted(to_scores(chosen[0][1], transpose), f"Excel sheet {sheet!r}")
        errors = []
        for name, cells in sheets:  # the first sheet that holds scores
            try:
                return _noted(to_scores(cells, transpose), f"Excel sheet {name!r}")
            except ValueError as e:
                errors.append(f"{name}: {e}")
        raise ValueError("No sheet holds per-item scores. " + " ".join(errors))
    cells, fmt = cells_from_text(path.read_text(encoding="utf-8", errors="replace"))
    return _noted(to_scores(cells, transpose), fmt)


def _noted(s: Scores, note: str) -> Scores:
    s.notes.insert(0, note)
    return s


# ------------------------------------------------------------------ evaluation logs
_NOT_SCORE = re.compile(r"^num_|batch_size|tokens|_time|runtime|truncat|finish|logprob|bytes|length|inference|cost|"
                        r"perplexity|bits_per|calibration|ece_|platt|selective|max_prob|_count$", re.I)
_PRIORITY = ["acc", "exact_match", "acc_norm", "prompt_level_strict_acc", "chain_of_thought_correctness",
             "quasi_exact_match", "match", "accuracy", "choice", "includes", "model_graded_qa",
             "ifeval_strict_accuracy", "omni_math_accuracy", "wildbench_score_rescaled"]


def score_value(v) -> float:
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)):
        return float(v) if np.isfinite(v) else float("nan")
    if isinstance(v, str):
        u = v.strip().upper()
        return {"C": 1.0, "I": 0.0, "N": 0.0, "P": 0.5}.get(u, to_number(v))
    if isinstance(v, list) and v:
        a = [score_value(e) for e in v]
        return float(np.mean(a)) if all(np.isfinite(a)) else float("nan")
    return float("nan")


def is_log(path: Path) -> bool:
    return path.is_dir() or path.suffix.lower() in (".jsonl", ".json", ".eval")


@dataclass
class Logs:
    records: list  # (model, task, item, metric, value)
    metrics: list[str]
    tasks: list[str]
    kinds: list[str]


def read_logs(paths) -> Logs:
    files = []
    for p in map(Path, paths):
        files += [f for f in sorted(p.rglob("*")) if f.is_file()] if p.is_dir() else [p]
    recs, kinds = [], []

    def add(model, task, item, metric, v):
        if np.isfinite(v):
            recs.append((model, task, f"{task} #{item}", metric, v))

    by_dir: dict[Path, list[Path]] = {}
    for f in files:
        by_dir.setdefault(f.parent, []).append(f)
    # lm-evaluation-harness: the latest samples file per (model, task)
    latest = {}
    for d, fs in by_dir.items():
        model = None
        for f in fs:
            if re.match(r"^results_.*\.json$", f.name, re.I):
                try:
                    j = json.loads(f.read_text())
                except (ValueError, UnicodeDecodeError):
                    continue
                args = str((j.get("config") or {}).get("model_args") or "")
                model = (j.get("model_name") or (re.search(r"pretrained=([^,]+)", args) or [None, None])[1]
                         or (j.get("model_name_sanitized") or "").replace("__", "/") or model)
        if not model and d.name:
            model = d.name.replace("__", "/")
        for f in fs:
            if f.suffix.lower() != ".jsonl":
                continue
            m = re.match(r"^samples_(.+?)_(\d{4}-\d{2}-\d{2}T[\d\-.:]+)\.jsonl$", f.name, re.I)
            task = m.group(1) if m else re.sub(r"^samples_", "", f.stem)
            who, stamp = model or f.stem, m.group(2) if m else ""
            if (who, task) not in latest or latest[(who, task)][1] < stamp:
                latest[(who, task)] = (f, stamp)
    for (model, task), (f, _) in latest.items():
        n = 0
        with open(f, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                try:
                    o = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(o, dict) or "doc_id" not in o:
                    continue
                n += 1
                filt = f" ({o['filter']})" if o.get("filter") and o["filter"] != "none" else ""
                for k in o.get("metrics") or []:
                    add(model, task, o["doc_id"], k + filt, score_value(o.get(k)))
        if n and "lm-evaluation-harness" not in kinds:
            kinds.append("lm-evaluation-harness")
    # HELM run folders
    for d, fs in by_dir.items():
        stats = next((f for f in fs if f.name == "per_instance_stats.json"), None)
        if stats is None:
            continue
        spec_f = next((f for f in fs if f.name == "run_spec.json"), None)
        spec = json.loads(spec_f.read_text()) if spec_f else {}
        run = d.name or spec.get("name", "run")
        model = (spec.get("adapter_spec") or {}).get("model") or (
            (re.search(r"model=([^,]+)", run) or [None, ""])[1].replace("_", "/", 1)) or run
        task = (spec.get("name") or run).split(":")[0]
        for e in json.loads(stats.read_text()):
            if e.get("train_trial_index", 0) != 0:
                continue
            for st in e.get("stats", []):
                n = st.get("name", {})
                if n.get("perturbation") or (n.get("split") and n["split"] != "test") or _NOT_SCORE.search(n.get("name", "")):
                    continue
                add(model, task, e["instance_id"], n["name"], float(st.get("mean", float("nan"))))
        if "HELM" not in kinds:
            kinds.append("HELM")
    # Inspect logs
    for f in files:
        head, samples = None, []
        if f.suffix.lower() == ".eval":
            try:
                z = zipfile.ZipFile(f)
            except zipfile.BadZipFile:
                continue
            head = json.loads(z.read("header.json"))
            samples = [json.loads(z.read(n)) for n in z.namelist() if re.match(r"^samples/.+\.json$", n)]
        elif f.suffix.lower() == ".json" and not f.name.startswith("results_") and f.name not in ("per_instance_stats.json", "run_spec.json"):
            try:
                j = json.loads(f.read_text())
            except (ValueError, UnicodeDecodeError):
                continue
            if not isinstance(j, dict) or "eval" not in j or not isinstance(j.get("samples"), list):
                continue
            head, samples = j, j["samples"]
        if not head or "eval" not in head:
            continue
        model, task = head["eval"].get("model"), head["eval"].get("task")
        for s in samples:
            sc = s.get("scores") or ({"score": s["score"]} if s.get("score") else {})
            for k, v in sc.items():
                add(model, task, s.get("id"), k, score_value((v or {}).get("value")))
        if "Inspect" not in kinds:
            kinds.append("Inspect")
    if not recs:
        raise ValueError("No per-item scores found. Expected lm-evaluation-harness samples_*.jsonl files (run with "
                         "--log_samples), HELM run folders, or Inspect logs.")
    stat = {}
    for model, _, _, metric, v in recs:
        s = stat.setdefault(metric, {"n": 0, "models": set(), "ok": True})
        s["n"] += 1
        s["models"].add(model)
        s["ok"] &= 0 <= v <= 1
    rank = lambda m: _PRIORITY.index(re.sub(r" \(.*\)$", "", m)) if re.sub(r" \(.*\)$", "", m) in _PRIORITY else len(_PRIORITY)
    metrics = sorted((m for m, s in stat.items() if s["ok"] and len(s["models"]) >= 2),
                     key=lambda m: (-len(stat[m]["models"]), rank(m), -stat[m]["n"]))
    if not metrics:
        raise ValueError("Found scores for only one model, or no score between 0 and 1. Give the logs of at least two models.")
    return Logs(recs, metrics, sorted({r[1] for r in recs}), kinds)


def logs_to_scores(logs: Logs, metric: str | None = None, task: str | None = None) -> Scores:
    metric = metric or logs.metrics[0]
    if metric not in logs.metrics:
        raise ValueError(f"No metric {metric!r} in the logs; the metrics are {logs.metrics}.")
    recs = [(m, it, v) for m, t, it, me, v in logs.records if me == metric and (not task or t == task)]
    out = pivot(recs, [f"{' and '.join(logs.kinds)} logs", f"metric {metric}"])
    return out


def load(paths, sheet: str | None = None, transpose: bool = False, metric: str | None = None,
         task: str | None = None) -> Scores:
    """A table file, or evaluation logs (files or folders), as per-item scores."""
    paths = [Path(p) for p in paths]
    for p in paths:
        if not p.exists():
            raise ValueError(f"{p} does not exist.")
    if len(paths) > 1 or any(is_log(p) for p in paths):
        return logs_to_scores(read_logs(paths), metric, task)
    return read_table(paths[0], sheet, transpose)
