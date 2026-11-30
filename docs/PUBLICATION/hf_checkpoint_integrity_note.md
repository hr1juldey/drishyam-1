# HF checkpoint integrity incident — vision champion (2026-11-29)

## What happened
- 2026-11-27 14:52 IST: `v5a/best.pt` uploaded to `riju279/drishyam-vision-decision-270m`
  (sha256 `cff2de426680abba…`).
- 2026-11-27 19:14 IST: local `runs/g2-row-sft-v5a/best.pt` was re-saved by the eval
  chain (sha256 `4b1e4804362382f3…`) — i.e. the final champion checkpoint post-dates
  the upload. The HF copy is an EARLIER best.
- 2026-11-29: tensor-level comparison (torch.equal, 1,424 tensors): 258 mismatched,
  max|Δ| 0.019 → genuinely different weights, not archive noise.

## Which file is authoritative
The LOCAL file (`runs/g2-row-sft-v5a/best.pt`, sha `4b1e4804…`). It produced:
- SROIE benchmark 95.89 acc / 0.9878 AUC / 0.0203 ECE,
- CORD v2 zero-shot 94.55/0.9801/0.0168 (ledger row 7),
- FindIt zero-shot 94.86/0.9856/0.0339 clean + 0.711 detection (ledger row 9),
- all TS-polish measurements (row 8).

## Resolution
2026-11-29: local champion re-uploaded to HF, replacing the stale copy. Anyone who
pulled the model between 11-27 14:52 and this fix must re-pull. Both shas recorded
here for the paper's reproducibility appendix.

## Standing rule
Every future HF model upload must be followed by a sha256 read-back against the
local source file before the upload is called complete (same discipline as the
MLflow read-back law).
