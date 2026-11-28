---
license: cc-by-4.0
task_categories:
- visual-question-answering
tags:
- receipts
- document-understanding
- verification
- calibration
- benchmark
- decision-model
size_categories:
- 1K<n<10K
---

# SROIE Receipt-Verification v1

A public, frozen benchmark for **document verification**: given a scanned receipt image
and a claim about it ("does the total read **X**?"), the model must answer **Yes/No**
*and* attach an honest confidence. Accuracy alone does not win here — the leaderboard
tracks **accuracy, AUC, and calibration (ECE) together**, because a verifier that is
right but overconfident is dangerous in deployment.

**Current champion (2026-11-27): drishyam v5-A, 270M parameters — 95.89% accuracy,
AUC 0.9878, ECE 0.0203.** We invite larger models to try to beat it. Yes, really —
that is what the benchmark is for.

## Protocol (v1, frozen)

- **Pool**: the official SROIE 400-image test pool as identifiable = **361 test
  receipts** carrying public Task-3 KIE gold (347 original + 14 recovered), sourced
  from the test split of HF dataset `jsdnrs/ICDAR2019-SROIE` (CC-BY-4.0). The other
  39/400 images have no public Task-3 gold anywhere.
- **Rows**: per receipt × field ∈ {total, date, company} × {TRUE, FALSE}
  = **2,166 rows, exactly 50/50 balanced**. TRUE quotes the receipt's gold value
  verbatim ("Does the total on this receipt read *X*? Answer No or Yes.").
  FALSE quotes a deterministic perturbation — another receipt's same-field gold
  value, drawn by `Random("2026:<receipt_key>:<field>")` from the pool of other
  receipts' values, never equal to the receipt's own gold.
- **Rows digest (sha256, first 16 hex)**: `373d16ee6fab6c2d`. Any reproduction of
  the row set must match this digest.
- **Contamination check**: the pinned `Voxel51/scanned_receipts` snapshot (712
  receipts, trainval-side) contains **zero** official-test receipt IDs; the
  champion's adaptation data (SROIE *trainval*, 625 receipts) has **zero overlap**
  with this test pool, verified by receipt-ID join.
- **Metrics**: accuracy; AUC of p_yes vs gold; **ECE (15 bins, confidence of the
  chosen answer)**; per-field breakdowns. Missing row_ids count as wrong answers
  with p_yes = 0.5 (boards' failed-answer convention).

## How to enter (any model, any stack)

1. Get the 361 receipt images (`jsdnrs/ICDAR2019-SROIE`, test split) and `rows.jsonl`
   from this repo.
2. For every `row_id`, produce `{"answer": "Yes"|"No", "p_yes": float}` — one JSON
   object mapping all 2,166 row_ids. Any model, any API, any prompt. Only the answer
   and its confidence matter.
3. Score yourself: `python scorer.py --rows rows.jsonl --pred your_predictions.json`
   — the *same scorer that produced the champion's numbers* (verified against both
   released baselines to 4 decimals).
4. Submit: open a discussion with your predictions file attached (or a PR adding
   `submissions/<name>.json` + a leaderboard row). Please disclose if your model saw
   SROIE test data in training — undisclosed training on the public split voids the
   entry (standard rule; here it is also checkable via the fixed receipt-ID set).

## Leaderboard (v1 — dated, prediction files released)

| date | entry | params | acc | AUC | ECE | predictions |
|---|---|---|---|---|---|---|
| 2026-11-27 | **drishyam v5-A** (v4-init + SROIE-trainval adaptation, 2 ep) | 270M | **0.9589** | **0.9878** | **0.0203** | `baselines/v5a_predictions.json` |
| 2026-11-27 | drishyam v4 (balanced-pair, synthetic-only) | 270M | 0.4991 | 0.5166 | 0.3159 | `baselines/v4_predictions.json` |
| 2026-11-26 | drishyam v2 (synthetic-only) | 270M | 0.5125 | 0.5156 | ~0.25 | (numbers from `docs/BENCHMARK_LEDGER.md`, rows digest identical) |

Published reference numbers on the *same images* but a **different task** (KIE string
extraction, not verification): SROIE Task-3 best Hmean 90.49 (ICDAR 2019);
Qwen2-VL-72B 75.50. They are not comparable to verification rows — but they mark the
domain's reference systems.

## Reading-proof gate (planned v1.1)

Verification benchmarks can be gamed by answer priors ("usually say Yes") without
reading the document at all — we documented this failure mode in our own project
(two differently-built models scoring an identical broken number). v1.1 adds an
optional **blank-image ablation column**: the same claims asked with the receipt
blacked out; a model whose answers barely change is riding priors, and its entry is
flagged. We built the instrument; challengers may run it on themselves.

## License & provenance

- Rows, scorer, builder: MIT (code) — derived from public SROIE Task-3 gold
  (ICDAR 2019 competition data; images stay at the CC-BY-4.0 source dataset, we
  redistribute claims + labels + receipt-IDs only).
- Champion model: `riju279/drishyam-vision-decision-270m` (license `gemma`),
  checkpoint `v5a/best.pt`, eval tables attached there.
- Full campaign chronology and dated ledger: `github.com/hr1juldey/drishyam-1`
  (`docs/BENCHMARK_LEDGER.md`, `docs/PUBLICATION/`).

From Hrijul — formerly R&D, Ashva.
