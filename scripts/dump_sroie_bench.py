"""Dump the SROIE-verification-v1 public rows — byte-identical to the scored eval rows.

Uses eval_sroie's own pure functions (load_official_test + build_verification_rows,
seed 2026) and asserts the rows digest matches the ledger-recorded 373d16ee6fab6c2d.
Output: rows.jsonl (2,166 rows) + submission-format baseline prediction files.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from drishyam.eval_sroie import (  # noqa: E402
    SEED,
    build_verification_rows,
    load_official_test,
    question_template,
    sha256_rows,
)

OUT = Path.home() / ".hermes/cache/scratch/sroie_bench"
OUT.mkdir(parents=True, exist_ok=True)

receipts = load_official_test()
rows = build_verification_rows(receipts, SEED)
digest = sha256_rows(rows)
print(f"receipts={len(receipts)} rows={len(rows)} digest={digest}")
assert digest.startswith("373d16ee6fab6c2d"), f"digest mismatch: {digest} — rows drifted from the ledger protocol"

with (OUT / "rows.jsonl").open("w") as f:
    for r in rows:
        f.write(json.dumps({
            "row_id": r["row_id"],
            "receipt_key": r["receipt_key"],
            "field": r["field"],
            "claim_type": r["claim_type"],
            "question": question_template(r["field"], r["claimed"]),
            "gold": r["answer"],  # "Yes" (TRUE claim) / "No" (FALSE claim)
        }) + "\n")
print("rows.jsonl written")

# baseline prediction files (submission format) from our dumped probabilities
for name in ("v4", "v5a"):
    src = ROOT / f"artifacts/sroie_{name}_probs.json"
    if not src.exists():
        print(f"skip {name}: no probs dump")
        continue
    p = json.loads(src.read_text())
    preds = {rid: {"answer": ("Yes" if p >= 0.5 else "No"), "p_yes": round(float(p), 6)}
             for rid, p in zip(p["row_ids"], p["p_yes"], strict=True)}
    (OUT / f"{name}_predictions.json").write_text(json.dumps(preds, indent=1))
    assert len(preds) == len(rows)
    print(f"{name}_predictions.json written ({len(preds)} rows)")
