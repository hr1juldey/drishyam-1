#!/usr/bin/env python3
"""Official scorer for SROIE receipt-verification v1.

Usage:
    python scorer.py --rows rows.jsonl --pred your_predictions.json

Prediction format (JSON object):
    {"<row_id>": {"answer": "Yes"|"No", "p_yes": 0.0..1.0}, ...}

All 2,166 row_ids must be present (missing rows count as wrong, p_yes=0.5,
matching the boards' failed-answer convention). Metrics: accuracy, AUC
(p_yes vs gold), 15-bin ECE, and per-field breakdown. No dependencies
beyond numpy.
"""
import argparse
import json

import numpy as np


def ece15(conf: np.ndarray, correct: np.ndarray) -> float:
    n = len(conf)
    total = 0.0
    for b in range(15):
        lo, hi = b / 15, (b + 1) / 15
        m = (conf >= lo) & (conf < hi if b < 14 else conf <= hi)
        if m.sum():
            total += m.sum() / n * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def auc(scores: np.ndarray, pos: np.ndarray) -> float:
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    # average ranks for ties
    for s in np.unique(scores):
        m = scores == s
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    n_pos, n_neg = pos.sum(), (~pos).sum()
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True, help="rows.jsonl from this dataset")
    ap.add_argument("--pred", required=True, help="your predictions JSON")
    ap.add_argument("--name", default="entry", help="label printed in the summary")
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.rows)]
    gold = {r["row_id"]: r["gold"] for r in rows}
    fields = {r["row_id"]: r["field"] for r in rows}
    pred = json.load(open(a.pred))

    missing = [rid for rid in gold if rid not in pred]
    answers, p_yes, correct, pos, field_of, conf = [], [], [], [], [], []
    for rid, g in gold.items():
        e = pred.get(rid) or {}
        ans = e.get("answer", "No")
        p = float(e.get("p_yes", 0.5))
        answers.append(1.0 if ans == g else 0.0)
        p_yes.append(p)
        pos.append(1.0 if g == "Yes" else 0.0)
        correct.append(1.0 if (p >= 0.5) == (g == "Yes") else 0.0)
        conf.append(max(p, 1.0 - p))  # confidence of the CHOSEN answer (max-class)
        field_of.append(fields[rid])
        if rid in missing:
            pass

    answers, p_yes, correct, pos = map(np.asarray, (answers, p_yes, correct, pos))
    out = {
        "name": a.name,
        "n": len(gold),
        "n_missing": len(missing),
        "accuracy": round(float(answers.mean()), 4),
        "auc_p_yes": round(auc(p_yes, pos.astype(bool)), 4),
        "ece15": round(ece15(np.asarray(conf), correct.astype(bool)), 4),
        "per_field": {},
    }
    for f in ("total", "date", "company"):
        m = np.array(field_of) == f
        out["per_field"][f] = {
            "accuracy": round(float(answers[m].mean()), 4),
            "auc_p_yes": round(auc(p_yes[m], pos[m].astype(bool)), 4),
        }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
