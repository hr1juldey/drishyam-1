"""CORD receipt verification — zero-shot pathway baseline (second-domain claim).

Protocol (ledger-defined here, precedent: eval_sroie v1):
- Pool: the OFFICIAL CORD v2 test split (100 receipts, naver-clova-ix/cord-v2 parquet).
- Fields: total (gt_parse.total.total_price, 100/100), price (gt_parse.menu[0].price,
  100/100), subtotal (gt_parse.sub_total.subtotal_price, ~66/100 presence — per-field n
  reported). CORD v2 removed store_info/payment_info and carries NO date field in the
  test gt_parse (verified across all 100 rows) — the SROIE date/company probes have no
  CORD counterpart and are dropped, not imputed.
- Rows: per receipt x field-present x {TRUE gold-verbatim, FALSE cross-receipt same-field
  value, rng seeded per (receipt_key, field) under seed 2026, pool excludes this gold} ->
  exactly 50/50 per field. Template IDENTICAL to SROIE: 'Does the {field} on this receipt
  read "{value}"? Answer No or Yes.'
- Model: runs/g2-row-sft-v5a/best.pt (champion), ZERO CORD training — this is the
  law-24 zero-shot pathway baseline: alive-vs-dead before any GPU fine-tune ask.
- Embed convention identical: image bytes -> RGB -> fp32 [0,1] -> bilinear 896x896 ->
  frozen tower -> projector ([256,640]), model.float(), raw softmax (no TS: gate2 temps
  are synthetic-val-fitted, documented OOD-nontransferable).
- Keys: parquet carries no filename (image.path=None) -> stable index keys cord_test_NNN
  in row order; the rows digest pins the mapping.
"""
import argparse
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import pyarrow.parquet as pq
import torch

from drishyam.eval_sroie import (
    EMBED_BATCH,
    FIELDS as _SROIE_FIELDS,  # noqa: F401  (unused; CORD fields defined below)
    NOUL_OPTIONS,
    ROW_BATCH_RECEIPTS,
    SEED,
    binary_auc,
    ece15,
    embed_receipts,
    image_bytes_tensor,
    metric_block,
    predict_rows,
    question_template,
    row_case,
)
from drishyam.tokenize import question_text

ROOT = Path(__file__).resolve().parents[2]
CORD_DIR = ROOT / "runs" / "hub_ref" / "cord" / "data"
TEST_PARQUET = CORD_DIR / "test-00000-of-00001-9c204eb3f4e11791.parquet"
FIELDS = ("total", "price", "subtotal")


def load_cord_test(parquet_path: Path | None = None) -> list[dict]:
    """CORD v2 test parquet -> [{key, image_bytes, gold:{field: value-or-missing}}]."""
    path = parquet_path or TEST_PARQUET
    if not path.exists():
        raise FileNotFoundError(f"CORD test parquet missing: {path}")
    table = pq.read_table(path)
    receipts: list[dict] = []
    for i, row in enumerate(table.to_pylist()):
        gt = json.loads(row["ground_truth"]).get("gt_parse", {}) or {}
        gold: dict[str, str] = {}
        total = gt.get("total") or {}
        if isinstance(total, dict) and total.get("total_price"):
            gold["total"] = str(total["total_price"]).strip()
        menu = gt.get("menu") or []
        if isinstance(menu, dict):  # CORD quirk: menu as {"0": {...}, ...}
            menu = [menu[k] for k in sorted(menu.keys(), key=str)]
        if isinstance(menu, list) and menu and isinstance(menu[0], dict) and menu[0].get("price"):
            gold["price"] = str(menu[0]["price"]).strip()
        sub = gt.get("sub_total") or {}
        if isinstance(sub, dict) and sub.get("subtotal_price"):
            gold["subtotal"] = str(sub["subtotal_price"]).strip()
        receipts.append({
            "key": f"cord_test_{i:03d}",
            "image_bytes": row["image"]["bytes"],
            "gold": gold,
        })
    n_gold = {f: sum(1 for r in receipts if f in r["gold"]) for f in FIELDS}
    print(f"CORD test receipts={len(receipts)} gold presence={n_gold}", flush=True)
    return receipts


def false_claim_pool(receipts: list[dict], field: str) -> list[str]:
    return sorted({r["gold"][field] for r in receipts if field in r["gold"]})


def draw_false_claim(receipts: list[dict], field: str, receipt: dict, seed: int) -> str:
    gold = receipt["gold"][field]
    pool = [v for v in false_claim_pool(receipts, field) if v != gold]
    if not pool:
        raise ValueError(f"{receipt['key']}/{field}: no false-claim candidate pool")
    return random.Random(f"{seed}:{receipt['key']}:{field}").choice(pool)


def build_verification_rows(receipts: list[dict], seed: int = SEED) -> list[dict]:
    """Per receipt x field-present x {TRUE, FALSE}; per-receipt prefix balance. Max 6
    rows/receipt (total+price+subtotal) keeps predict_rows' 6-row stride valid."""
    rows: list[dict] = []
    for r in sorted(receipts, key=lambda x: x["key"]):
        for field in FIELDS:
            if field not in r["gold"]:
                continue
            gold = r["gold"][field]
            wrong = draw_false_claim(receipts, field, r, seed)
            rows.append({"row_id": f"{r['key']}:{field}:true", "receipt_key": r["key"],
                         "field": field, "claim_type": "true", "claimed": gold,
                         "gold": gold, "answer": "Yes"})
            rows.append({"row_id": f"{r['key']}:{field}:false", "receipt_key": r["key"],
                         "field": field, "claim_type": "false", "claimed": wrong,
                         "gold": gold, "answer": "No"})
    return rows


def sha256_rows(rows: list[dict]) -> str:
    import hashlib
    h = hashlib.sha256()
    for r in sorted(rows, key=lambda x: x["row_id"]):
        h.update(json.dumps(r, sort_keys=True).encode())
    return h.hexdigest()[:16]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/g2-row-sft-v5a/best.pt")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--limit", type=int, default=0, help="cap receipts (smoke)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="artifacts/cord_table_zs.json")
    a = ap.parse_args()

    receipts = load_cord_test()
    if a.limit:
        receipts = receipts[: a.limit]
    rows = build_verification_rows(receipts, a.seed)
    n_true = sum(1 for r in rows if r["claim_type"] == "true")
    digest = sha256_rows(rows)
    print(f"receipts={len(receipts)} rows={len(rows)} true={n_true} false={len(rows) - n_true} "
          f"digest={digest}", flush=True)

    from drishyam.eval_jevbench import load_model

    t0 = time.time()
    model, tok, fixed_len, _state_len = load_model(ROOT / a.ckpt, a.device)
    model.float()
    # widen guard: a CORD claim longer than the ckpt's train-time length would be
    # silently truncated by predict_rows padding — measure, never assume.
    lens = [len(tok(question_text(row_case(r)), add_special_tokens=True)["input_ids"])
            for r in rows]
    need = max(lens)
    if need > fixed_len:
        print(f"widening fixed_len {fixed_len} -> {need}", flush=True)
        fixed_len = need
    print(f"model loaded fixed_len={fixed_len} max_row_tokens={need}", flush=True)

    page_embs = embed_receipts(model, receipts, a.device)
    t_embed = time.time() - t0
    print(f"embedded {len(page_embs)} receipts in {t_embed:.1f}s "
          f"({len(page_embs) / max(t_embed, 1e-9) * 60:.1f}/min)", flush=True)

    t1 = time.time()
    probs_all = predict_rows(model, tok, rows, page_embs, fixed_len, a.device)
    t_fwd = time.time() - t1
    print(f"forwarded {len(probs_all)} rows in {t_fwd:.1f}s", flush=True)

    table: dict = {
        "benchmark": "CORD v2 test — receipt verification, zero-shot pathway baseline",
        "protocol_built_at_commit": os.popen("git rev-parse --short HEAD").read().strip(),
        "ckpt": a.ckpt,
        "trained_on_cord": False,
        "seed": a.seed,
        "rows_digest_sha256_16": digest,
        "n_receipts": len(receipts),
        "n_rows": len(rows),
        "fields": FIELDS,
        "metrics_overall": metric_block(rows, probs_all),
    }
    for field in FIELDS:
        idx = [i for i, r in enumerate(rows) if r["field"] == field]
        if idx:
            table[f"metrics_{field}"] = metric_block(
                [rows[i] for i in idx], [probs_all[i] for i in idx])
    (ROOT / a.out).write_text(json.dumps(table, indent=2))
    print(json.dumps({"overall": table["metrics_overall"],
                      "total": table.get("metrics_total"),
                      "price": table.get("metrics_price"),
                      "subtotal": table.get("metrics_subtotal"),
                      "digest": digest, "n_rows": len(rows)}, indent=1), flush=True)
    print(f"WROTE {a.out}", flush=True)

    # MLflow (experiment the dashboard watches; failure can never kill the verdict)
    try:
        import mlflow
        mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'runs' / 'mlflow.db'}")
        mlflow.set_experiment("drishyam-doc")
        with mlflow.start_run(run_name=f"cord-zs-{Path(a.ckpt).parent.name}"):
            mlflow.log_params({"ckpt": a.ckpt, "seed": a.seed, "n_rows": len(rows),
                               "device": a.device, "digest": digest})
            for name, blk in [("overall", table["metrics_overall"])] + [
                    (f, table.get(f"metrics_{f}")) for f in FIELDS]:
                if blk:
                    for k, v in blk.items():
                        if isinstance(v, (int, float)):
                            mlflow.log_metric(f"{name}.{k}", float(v))
        print("mlflow logged (drishyam-doc)", flush=True)
    except Exception as exc:  # noqa: BLE001 — dashboard failure must not eat the result
        print(f"mlflow logging failed (verdict intact): {exc}", flush=True)


if __name__ == "__main__":
    main()
