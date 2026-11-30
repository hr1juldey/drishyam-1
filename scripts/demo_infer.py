"""One-command demo: ask the 270M verifier a true/false claim about a receipt image.

Usage:
  uv run python scripts/demo_infer.py --image receipt.jpg --field total --value "9.00"
  uv run python scripts/demo_infer.py --image receipt.jpg --field company --value "ACME Corp"

Fields: total | date | company  (the SROIE verification contract).
Prints P(Yes) for the claimed value AND for a mutated wrong value, so the demo
shows both sides of the decision in one run. CPU is the default device.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from drishyam.eval_jevbench import load_model  # noqa: E402
from drishyam.eval_sroie import (  # noqa: E402
    NOUL_OPTIONS,
    PAGE_TOKENS,
    SLOT,
    image_bytes_tensor,
    question_text,
    row_case,
    vision_modules,
)

FIELDS = ("total", "date", "company")


def mutate(value: str) -> str:
    """Plausible wrong value: bump the last digit, else append a char."""
    for i in range(len(value) - 1, -1, -1):
        if value[i].isdigit():
            d = str((int(value[i]) + 3) % 10)
            return value[:i] + d + value[i + 1:]
    return value + "X"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/g2-row-sft-v5a/best.pt")
    ap.add_argument("--image", required=True)
    ap.add_argument("--field", default="total", choices=FIELDS)
    ap.add_argument("--value", required=True, help="the value being claimed")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    model, tok, fixed_len, _ = load_model(ROOT / a.ckpt, a.device)
    raw = Path(a.image).read_bytes()
    tower, proj = vision_modules(model.bb)
    w_dtype = next(tower.parameters()).dtype
    px = image_bytes_tensor(raw)[None].to(a.device, dtype=w_dtype)
    emb = proj(tower(px).last_hidden_state)[0].float().cpu()
    page_embs = {"demo": emb}

    rows = [
        {"row_id": "demo:true", "receipt_key": "demo", "field": a.field,
         "claimed": a.value},
        {"row_id": "demo:false", "receipt_key": "demo", "field": a.field,
         "claimed": mutate(a.value)},
    ]
    # Same forward as eval_sroie.predict_rows, but pages carry the MODEL dtype:
    # predict_rows pins fp32 (GPU path); CPU bf16 weights need matching input.
    m_dtype = next(model.parameters()).dtype
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    slot_id = tok.convert_tokens_to_ids(SLOT)
    pages = page_embs["demo"][None].to(a.device, dtype=m_dtype)
    page_mask = torch.ones(1, PAGE_TOKENS, dtype=torch.long, device=a.device)
    q_texts = [question_text(row_case(r)) for r in rows]
    raws = [tok(t, add_special_tokens=True)["input_ids"] for t in q_texts]
    dec_ids = torch.tensor([r + [pad] * (fixed_len - len(r)) for r in raws],
                           device=a.device)
    dec_mask = torch.tensor(
        [[1] * len(r) + [0] * (fixed_len - len(r)) for r in raws], device=a.device)
    slot_pos = [(torch.tensor(r, device=a.device) == slot_id).nonzero().flatten()
                for r in raws]
    row_case_idx = torch.zeros(len(rows), dtype=torch.long, device=a.device)
    with torch.inference_mode():
        out = model.forward_row(pages, page_mask, dec_ids, dec_mask, slot_pos,
                                row_case_idx)
    probs = [torch.softmax(logit.float(), -1).cpu().numpy() for logit in out]
    print(f'image  : {a.image}')
    print(f'claim  : the {a.field} reads "{a.value}"')
    for row, p in zip(rows, probs, strict=False):
        p_yes = float(p[NOUL_OPTIONS.index("Yes")])
        verdict = "YES - claim supported" if p_yes > 0.5 else "NO - claim rejected"
        tag = "claimed " if row["row_id"].endswith(":true") else "mutated "
        print(f'{tag}: P(Yes) = {p_yes:.4f}  ->  {verdict}')


if __name__ == "__main__":
    main()
