"""FindIt (ICDAR 2023 "Find it again!") — receipt-forgery claim verification, zero-shot.

Entry 1 of the tampering-lane plan (~/.hermes/plans/2026-11-28_phase-B-tampering-lane.md).

Protocol (ledger-defined here):
- Pool: FindIt TEST split (218 receipts; 35 forged). Images: PNG + per-receipt OCR
  transcription; annotations: CSV `test.txt` (forged flag + VIA-style forgery JSON).
- Gold: FindIt receipt IDs are SROIE IDs -> joined against OUR SROIE gold:
  (a) SROIE-trainval labels (artifacts/gate2_labels_sroie_train.jsonl TRUE rows carry the
  original total/date/company values, 625 receipts) and (b) the official test pool
  (eval_sroie.load_official_test, 361 receipts). Receipts matching neither are skipped and
  counted. We never parse values out of FindIt transcriptions.
- Claims per gold-matched receipt: for each field with gold, a TRUE-original-value claim
  ('Does the {field} on this receipt read "{gold}"?') whose correct answer is "No" if that
  field carries a REAL modification on this receipt, "Yes" otherwise; plus a FALSE
  cross-receipt claim (seed 2026, never equal to gold), answer "No".
  Real modification = a region with Modified-area.IMI true AND Original-area 'no'
  (the dataset's own rule: copied-original regions do not change values) whose Entity type
  maps to the field: Total/payment->total, Company->company. FindIt has NO Date entity type
  -> date TRUE claims act as clean-Yes controls; Product/Metadata/Other do not map to
  SROIE task-3 fields and are out of claim scope (coverage reported honestly).
- Detection metric (receipt level, mirrors FindIt's image-based baselines): score =
  min over TRUE claims of P(Yes); forged if score < tau. Report AUC(score vs forged),
  detection rate on DETECTABLE forged receipts (>=1 real modification mapping to our
  fields) and false-positive rate on clean receipts across the tau sweep.
- Model: zero-shot (no FindIt training) — law-24 baseline before any GPU fine-tune ask.
  NOTE for the later fine-tune: FindIt's split is independent of SROIE's train/test split;
  the builder reports how many FindIt-test receipts sit in our SROIE-trainval adaptation
  set (a disclosure obligation for any future trained entry).
"""
import argparse
import ast
import csv
import hashlib
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np

from drishyam.eval_sroie import (
    NOUL_OPTIONS,
    binary_auc,
    embed_receipts,
    metric_block,
    predict_rows,
    question_template,
    row_case,
)
from drishyam.tokenize import question_text

ROOT = Path(__file__).resolve().parents[2]
FINDIT_DIR = ROOT / "runs" / "hub_ref" / "findit" / "extracted" / "findit2"
FIELDS = ("total", "date", "company")
ENTITY_TO_FIELD = {"Total/payment": "total", "Company": "company"}
SEED = 2026


def real_modified_entities(annotation: str) -> set[str]:
    """Entity types with a REAL modification = Original-area 'no' (the dataset's own
    rule: copied-original regions say 'yes' and do not change values). The IMI flag is
    an optional subtype label, absent on most real modifications (measured: 124/130 test
    regions have IMI absent) — it must NOT gate detectability."""
    out: set[str] = set()
    try:
        ann = ast.literal_eval(annotation)
    except Exception:
        return out
    for reg in ann.get("regions", []):
        ra = reg.get("region_attributes", {}) or {}
        et = ra.get("Entity type")
        if str(ra.get("Original area", "")).lower() == "no" and et in ENTITY_TO_FIELD:
            out.add(ENTITY_TO_FIELD[et])
    return out


def load_findit_test() -> list[dict]:
    rows = list(csv.DictReader(open(FINDIT_DIR / "test.txt")))
    out = []
    for r in rows:
        img = FINDIT_DIR / "test" / r["image"]
        out.append({
            "key": r["image"].removesuffix(".png"),
            "image_bytes": img.read_bytes(),
            "forged": r["forged"] == "1",
            "modified_fields": real_modified_entities(r["forgery annotations"])
                if r["forged"] == "1" else set(),
        })
    n_f = sum(r["forged"] for r in out)
    n_det = sum(1 for r in out if r["forged"] and r["modified_fields"])
    print(f"FindIt test: {len(out)} receipts, forged={n_f}, detectable(forged+field-map)={n_det}",
          flush=True)
    return out


def sroie_gold() -> tuple[dict[str, dict], dict[str, str]]:
    """receipt key -> {field: gold}; plus a key->source map ('trainval'|'testpool').

    The SROIE-trainval adaptation labels are QA-schema rows (NO claim_type field):
    polarity is the row_id suffix, and the original gold value is embedded in the
    question text ('Does the {field} on this receipt read "{value}"?'). TRUE rows
    carry the gold-verbatim claim — extract it; FALSE rows carry the perturbation
    and are skipped. Val labels carry the other 100 adaptation receipts.
    """
    import re

    gold: dict[str, dict] = {}
    src: dict[str, str] = {}
    pat = re.compile(r'read "(.*)"\? Answer No or Yes\.?$')
    for name in ("artifacts/gate2_labels_sroie_train.jsonl",
                 "artifacts/gate2_labels_sroie_val.jsonl"):
        p = ROOT / name
        if not p.exists():
            continue
        for line in open(p):
            row = json.loads(line)
            rid = row.get("row_id", "")
            parts = rid.split(":")
            if len(parts) != 3 or parts[2] != "true":
                continue
            key, field = parts[0], parts[1]
            m = pat.search(row.get("questions", [{}])[0].get("text", ""))
            if not m:
                continue
            gold.setdefault(key, {})[field] = m.group(1)
            src[key] = "trainval"
    from drishyam.eval_sroie import load_official_test
    for r in load_official_test():
        gold.setdefault(r["key"], r["gold"])
        src[r["key"]] = "testpool"
    return gold, src


def false_claim_pool(pool: list[dict], field: str) -> list[str]:
    return sorted({r["gold"][field] for r in pool if field in r["gold"]})


def build_rows(receipts: list[dict], seed: int = SEED) -> list[dict]:
    rows = []
    for r in sorted(receipts, key=lambda x: x["key"]):
        for field in FIELDS:
            if field not in r["gold"]:
                continue
            g = r["gold"][field]
            true_answer = "No" if field in r["modified_fields"] else "Yes"
            ctype = "true_forged" if field in r["modified_fields"] else "true_clean"
            rows.append({"row_id": f"{r['key']}:{field}:true", "receipt_key": r["key"],
                         "field": field, "claim_type": ctype, "claimed": g,
                         "gold": g, "answer": true_answer,
                         "gold_source": r.get("gold_source", "?")})
            pool = [v for v in false_claim_pool(receipts, field) if v != g]
            wrong = random.Random(f"{seed}:{r['key']}:{field}").choice(pool)
            rows.append({"row_id": f"{r['key']}:{field}:false", "receipt_key": r["key"],
                         "field": field, "claim_type": "false", "claimed": wrong,
                         "gold": g, "answer": "No",
                         "gold_source": r.get("gold_source", "?")})
    return rows


def sha256_rows(rows: list[dict]) -> str:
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
    ap.add_argument("--out", default="artifacts/findit_table_zs.json")
    a = ap.parse_args()

    receipts = load_findit_test()
    gold, src = sroie_gold()
    matched, unmatched, in_trainval = [], 0, 0
    for r in receipts:
        if r["key"] in gold:
            r["gold"] = gold[r["key"]]
            r["gold_source"] = src[r["key"]]
            in_trainval += src[r["key"]] == "trainval"
            matched.append(r)
        else:
            unmatched += 1
    clean = [r for r in matched if r["gold_source"] == "testpool"]
    leaky = [r for r in matched if r["gold_source"] == "trainval"]
    print(f"gold join: matched={len(matched)} (testpool CLEAN={len(clean)}, "
          f"trainval LEAKY={len(leaky)} — v5a trained on these gold values), "
          f"unmatched/skipped={unmatched}", flush=True)
    if a.limit:
        matched = matched[: a.limit]
    rows = build_rows(matched, a.seed)
    digest = sha256_rows(rows)
    by_type = {}
    for r in rows:
        by_type[r["claim_type"]] = by_type.get(r["claim_type"], 0) + 1
    print(f"receipts={len(matched)} rows={len(rows)} by_type={by_type} digest={digest}",
          flush=True)

    from drishyam.eval_jevbench import load_model

    t0 = time.time()
    model, tok, fixed_len, _state_len = load_model(ROOT / a.ckpt, a.device)
    model.float()
    lens = [len(tok(question_text(row_case(r)), add_special_tokens=True)["input_ids"])
            for r in rows]
    fixed_len = max(fixed_len, max(lens))
    print(f"model loaded fixed_len={fixed_len}", flush=True)

    page_embs = embed_receipts(model, matched, a.device)
    print(f"embedded {len(page_embs)} receipts in {time.time() - t0:.1f}s", flush=True)
    probs = predict_rows(model, tok, rows, page_embs, fixed_len, a.device)

    def block(sub_rows, sub_probs, source=None):
        if source is not None:
            keep = [i for i, r in enumerate(sub_rows) if r["gold_source"] == source]
            sub_rows = [sub_rows[i] for i in keep]
            sub_probs = [sub_probs[i] for i in keep]
        return metric_block(sub_rows, sub_probs)

    table = {
        "benchmark": "FindIt (ICDAR 2023) test — forgery claim verification, zero-shot",
        "ckpt": a.ckpt, "trained_on_findit": False, "seed": a.seed,
        "rows_digest_sha256_16": digest,
        "n_receipts": len(matched), "n_clean_testpool": len(clean),
        "n_leaky_trainval": len(leaky),
        "headline_note": "HEADLINE = testpool slice only (v5a never trained on these "
                         "gold values). The trainval-matched slice is v5a ADAPTATION "
                         "data — its metrics are reported as LEAKY and excluded from "
                         "every headline number.",
        "n_rows": len(rows), "rows_by_type": by_type,
        "metrics_overall_clean": block(rows, probs, source="testpool"),
        "metrics_overall_all": block(rows, probs),
    }
    for ctype in ("true_clean", "true_forged", "false"):
        idx = [i for i, r in enumerate(rows)
               if r["claim_type"] == ctype and r["gold_source"] == "testpool"]
        if idx:
            table[f"metrics_{ctype}_clean"] = block([rows[i] for i in idx],
                                                    [probs[i] for i in idx])
        idx_l = [i for i, r in enumerate(rows)
                 if r["claim_type"] == ctype and r["gold_source"] == "trainval"]
        if idx_l:
            table[f"metrics_{ctype}_leaky"] = block([rows[i] for i in idx_l],
                                                    [probs[i] for i in idx_l])

    # receipt-level forged detection: score = min P(Yes) over TRUE claims — CLEAN slice
    p_yes = {r["row_id"]: float(p[1]) for r, p in zip(rows, probs, strict=False)}
    clean_keys = {r["key"] for r in clean}
    det_scores, det_labels, det_keys = [], [], []
    for r in matched:
        if r["key"] not in clean_keys:
            continue
        t_claims = [p_yes[f"{r['key']}:{f}:true"] for f in FIELDS
                    if f"{r['key']}:{f}:true" in p_yes]
        if not t_claims:
            continue
        det_scores.append(min(t_claims))
        det_labels.append(1 if r["forged"] else 0)
        det_keys.append(r["key"])
    auc_det = binary_auc([-s for s in det_scores],  # higher = more forged
                         np.asarray(det_labels) == 1)
    clean_scores = [s for s, l in zip(det_scores, det_labels) if l == 0]
    detectable = {r["key"] for r in matched
                  if r["forged"] and r["modified_fields"] and r["key"] in clean_keys}
    sweep = {}
    n_clean = len(clean_scores)
    for tau in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        flagged = {k for k, s in zip(det_keys, det_scores) if s < tau}
        tp = len(flagged & detectable)
        fn = len(detectable) - tp
        n_clean_flagged = sum(1 for k, s in zip(det_keys, det_scores)
                              if s < tau and k not in detectable)
        sweep[str(tau)] = {"detectable_caught": tp, "detectable_total": len(detectable),
                           "missed": fn, "clean_flagged": n_clean_flagged,
                           "n_clean": n_clean}
    table["detection"] = {"score": "min P(Yes) over TRUE claims", "auc": auc_det,
                          "tau_sweep": sweep,
                          "note": "clean receipts flagging = false positives; detectable = "
                                  "forged with a real modification on a claimable field"}
    (ROOT / a.out).write_text(json.dumps(table, indent=2, default=str))
    print(json.dumps({k: table.get(k) for k in
                      ("metrics_overall_clean", "metrics_true_clean_clean",
                       "metrics_true_forged_clean", "metrics_false_clean",
                       "metrics_true_forged_leaky", "detection")}, indent=1,
                     default=str), flush=True)
    print(f"WROTE {a.out}", flush=True)

    try:
        import mlflow
        mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'runs' / 'mlflow.db'}")
        mlflow.set_experiment("drishyam-doc")
        with mlflow.start_run(run_name=f"findit-zs-{Path(a.ckpt).parent.name}"):
            mlflow.log_params({"ckpt": a.ckpt, "seed": a.seed, "n_rows": len(rows),
                               "device": a.device, "digest": digest,
                               "matched_trainval": in_trainval})
            for name, blk in [("overall_clean", table["metrics_overall_clean"])] + [
                    (c, table.get(f"metrics_{c}_clean")) for c in
                    ("true_clean", "true_forged", "false")]:
                if isinstance(blk, dict):
                    for k, v in blk.items():
                        if isinstance(v, (int, float)):
                            mlflow.log_metric(f"{name}.{k}", float(v))
            if isinstance(auc_det, float) and auc_det == auc_det:
                mlflow.log_metric("detection.auc", float(auc_det))
        print("mlflow logged (drishyam-doc)", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"mlflow logging failed (verdict intact): {exc}", flush=True)


if __name__ == "__main__":
    main()
