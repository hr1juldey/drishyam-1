"""Step-1 polish: ECE-optimal temperature refit for v5a (internal benchmark).

The eval fits per-primitive T by NLL on val; NLL-optimal is not ECE-optimal.
This script fits BOTH objectives on val and measures internal TEST ECE under
each, so the deployment TS choice is a measured decision, not a hope.
Run: uv run python -m drishyam.ts_polish --ckpt runs/g2-row-sft-v5a/best.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]


def ece15(probs: list, golds: list) -> float:
    conf = np.array([p.max() for p in probs])
    ok = np.array([float(p.argmax() == g.argmax()) for p, g in zip(probs, golds, strict=False)])
    bins = np.linspace(0.0, 1.0, 16)
    n = len(conf)
    e = 0.0
    for b in range(15):
        lo, hi = bins[b], bins[b + 1]
        m = (conf >= lo) & (conf < hi if b < 14 else conf <= hi)
        if m.sum():
            e += m.sum() / n * abs(ok[m].mean() - conf[m].mean())
    return float(e)


def apply_T(probs: list, T: float) -> list:
    out = []
    for p in probs:
        q = np.clip(np.asarray(p, dtype=float), 1e-12, 1.0) ** (1.0 / T)
        out.append(q / q.sum(-1, keepdims=True))
    return out


def nll_T(probs: list, golds: list, grid) -> float:
    best_t, best_n = grid[0], float("inf")
    for T in grid:
        n = 0.0
        for p, g in zip(probs, golds, strict=False):
            q = apply_T([p], T)[0]
            n -= float(np.log(max(q[g.argmax()], 1e-12)))
        if n < best_n:
            best_n, best_t = n, T
    return best_t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/g2-row-sft-v5a/best.pt")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    from drishyam.eval_gate2 import rows_embeds
    from drishyam.eval_jevbench import load_model
    from drishyam.train_gate2 import PageCache, fixed_len_for, load_cases

    cache = PageCache()
    val_cases, test_cases = load_cases("val"), load_cases("test")
    model, tok, fixed_len, _state_len = load_model(ROOT / a.ckpt, a.device)
    model.float()
    fixed_len = max(fixed_len, fixed_len_for(tok, val_cases + test_cases, cap=128))

    # prob cache: the decoder passes cost hours on CPU; a late crash in the fitting
    # code must never re-pay them (paid for twice on 2026-11-28 — line-86 crash).
    def _cache_path(name: str) -> Path:
        return ROOT / "artifacts" / f"ts_polish_v5a_{name}_probs.json"

    def _rows_from_cache(name: str, cases: list) -> list | None:
        p = _cache_path(name)
        if not p.exists():
            return None
        blob = json.loads(p.read_text())
        if blob.get("fixed_len") != fixed_len or len(blob.get("rows", [])) != len(cases):
            print(f"prob cache {name}: stale (len mismatch) — re-running", flush=True)
            return None
        rows = [{**r, "probs": np.asarray(r["probs"], dtype=float),
                 "gold": np.asarray(r["gold"], dtype=float)}
                for r in blob["rows"]]
        print(f"prob cache {name}: loaded {len(rows)} rows — forwards skipped", flush=True)
        return rows

    def _rows_to_cache(name: str, rows: list) -> None:
        serial = []
        for r in rows:
            rr = dict(r)
            for k in ("probs", "gold"):
                if isinstance(rr.get(k), np.ndarray):
                    rr[k] = [float(x) for x in rr[k].tolist()]
            serial.append(rr)
        _cache_path(name).write_text(json.dumps(
            {"fixed_len": fixed_len, "rows": serial}, default=str))

    val_rows = _rows_from_cache("val", val_cases)
    if val_rows is None:
        print("val pass...", flush=True)
        val_rows = rows_embeds(model, tok, val_cases, fixed_len, {}, cache, a.device, path="row")
        _rows_to_cache("val", val_rows)
    test_rows = _rows_from_cache("test", test_cases)
    if test_rows is None:
        print("test pass...", flush=True)
        test_rows = rows_embeds(model, tok, test_cases, fixed_len, {}, cache, a.device, path="row")
        _rows_to_cache("test", test_rows)

    grid = np.round(np.linspace(1.0, 12.0, 45), 3)
    report = {}
    for prim in ("noul", "choice", "score"):
        v = [r for r in val_rows if r["prim"] == prim]
        t = [r for r in test_rows if r["prim"] == prim]
        if not v:
            continue
        vg = [r["gold"] for r in v]
        tg = [r["gold"] for r in t]
        t_nll = nll_T([r["probs"] for r in v], vg, grid)
        t_ece = min(grid, key=lambda T: ece15(apply_T([r["probs"] for r in v], T), vg))
        raw_e = ece15(apply_T([r["probs"] for r in t], 1.0), tg)
        e_nll = ece15(apply_T([r["probs"] for r in t], t_nll), tg)
        e_ece = ece15(apply_T([r["probs"] for r in t], t_ece), tg)
        report[prim] = {"T_nll": float(t_nll), "T_ece": float(t_ece),
                        "test_ece_raw": round(raw_e, 4), "test_ece_T_nll": round(e_nll, 4),
                        "test_ece_T_ece": round(e_ece, 4), "n_val": len(v), "n_test": len(t)}
        print(prim, report[prim], flush=True)

    w_nll = sum(report[p]["n_test"] for p in report)
    w_ece = sum(report[p]["n_test"] * report[p]["test_ece_T_ece"] for p in report)
    report["overall_test_ece_T_ece"] = round(w_ece / w_nll, 4)
    print("OVERALL test ECE with ECE-optimal T:", report["overall_test_ece_T_ece"], flush=True)
    (ROOT / "artifacts/ts_polish_v5a.json").write_text(json.dumps(report, indent=2))
    print("WROTE artifacts/ts_polish_v5a.json", flush=True)


if __name__ == "__main__":
    main()
