# SPEC — billcheck-grpo

**Technical specification.** Status: Draft v1 · 2026-06-19. Numbers marked _(tunable)_ are starting
points to be confirmed empirically, not final.

---

## 1. System overview

```
itemized bill (text)  ──▶  [ small LLM (GRPO-trained) ]  ──▶  flagged errors (structured)
                                                                      │
                                                                      ▼
                                                        [ NCCI/MUE rules engine ]  ──▶  reward
                                                          (deterministic, public CMS tables)
```

The rules engine plays **two roles**: (a) at data-generation time it *verifies* "clean" bills are
truly clean and *labels* injected errors; (b) at training time it *is the reward*.

## 2. Input / output contract

### Input (bill, as text)
A list of line items. Minimal fields per line (UB-04 / CMS-1500 derived):
```
line_id | code (CPT/HCPCS number) | units | charge | date_of_service | modifier?
```
No AMA descriptor text required (see LICENSING.md). The model sees code **numbers**, units, dates.

### Output (model, structured)
```json
{
  "flags": [
    {"type": "unbundling", "lines": [3, 7], "rule": "NCCI-PTP", "detail": "12345/67890 col1/col2"},
    {"type": "mue_breach", "lines": [4], "rule": "MUE", "detail": "units 9 > cap 3"},
    {"type": "invalid_code", "lines": [9], "rule": "CODE-VALIDITY"},
    {"type": "duplicate", "lines": [2, 5], "rule": "DUPLICATE"}
  ]
}
```
A clean bill → `{"flags": []}`. The model is trained to emit this schema (format reward component).

## 3. The reward function (the core contribution)

For a bill `B` with ground-truth error set `G` (known because we injected them) and model-flagged set
`F`, the rules engine computes:

```
reward(B, F) = w_format · format_ok(F)
             + w_tp     · |true_positives|        (flagged a real, rule-confirmed error)
             - w_fp     · |false_positives|        (flagged something the rules say is fine)
             - w_fn     · |false_negatives|        (missed a real error)
             + w_rule   · rule_citation_correct    (named the right rule for each TP)
```

- A **true positive** = the flag's `(type, lines)` matches an actual rules-engine violation.
- A **false positive** is penalized **at least as hard as a miss** (`w_fp ≥ w_fn`) — false flags are
  the demo-killing failure mode and the trust-breaker. _(tunable; start w_fp=1.5, w_fn=1.0)_
- `format_ok` gates everything (malformed JSON → 0 or small floor).
- All terms are computed by **table lookup / set comparison** — no model, no judge.

**Anti-reward-hack guards:**
- Balanced clean:error data so "always flag" and "never flag" both score poorly.
- Per-type caps so the model can't farm reward by spamming one easy error type.
- Clean bills with `flags=[]` earn a positive format/correctness reward (teaches restraint).

## 4. Data

See [`DATASETS.md`](DATASETS.md) for sources. Generation pipeline:

1. Sample a plausible bill from the UB-04 / CMS-1500 field structure using **valid** HCPCS/CPT code
   numbers, sane units, valid dates.
2. Run the rules engine → confirm **clean** (no PTP conflict, no MUE breach). Keep as a negative.
3. Copy and **inject exactly one (or k) known error(s)**: duplicate a line / add an NCCI-conflicting
   code / push units past MUE / insert an invalid code. The injected error's identity = free label.
4. Mix: **~50% clean : 50% error** _(tunable — this ratio is a reported hyperparameter; it controls
   the always-flag vs never-flag failure modes)._

Scale target: **~50k bills** train _(tunable)_, ~5k val, ~5k held-out test, + a 200-bill hand-audited
sanity set.

## 5. Model

| Choice | Value | Rationale |
|---|---|---|
| **Student (fine-tuned)** | **Gemma-4 E4B (~4B)**, fallback E2B (~2B) | Fits single-GPU GRPO; "tiny model" flex; task is narrow rule-following, not world knowledge. |
| Scale-up fallback | Qwen3.6-27B | Only if E4B/E2B plateau on precision. Loses the "tiny" flex — report honestly. |
| **NOT the student** | GLM-5.2 (744B) | Inference-only (≥223GB even at 1-bit). Optional **teacher** for synthetic-bill / cold-start data **only** — not the reward, not the baseline. |
| Method | **Unsloth GRPO** (LoRA/QLoRA) | ~2× faster, ~70% less VRAM; the project's training engine. |
| Cold-start | Optional SFT on a few k generated examples before GRPO | Stabilizes format before RL. |

> ⚠️ Unsloth's docs publish *inference/LoRA* VRAM, not *GRPO* VRAM. GRPO adds rollout memory.
> Start E2B on ≤16GB, E4B comfortable on 24GB, headroom at 40GB+. Confirm empirically.

## 6. GRPO config (starting points — _tunable_)

| Param | Start value | Note |
|---|---|---|
| base | `unsloth/gemma-4-e4b` (or current Unsloth tag) | confirm exact HF id at build |
| LoRA r / alpha | 16 / 32 | standard |
| max_seq_len | 4096 | bills are short; raise only if needed |
| num generations (G) | 8 | GRPO group size |
| learning rate | 5e-6 | conservative for RL |
| batch / grad-accum | fit to GPU | see INFRA.md |
| reward | the §3 function | deterministic |
| KL / clip | TRL/Unsloth defaults | tune if it collapses |
| logging | **wandb if `WANDB_API_KEY` set, else stdout** | log reward/mean, TP/FP/FN, KL per step |

> **Logging.** `train_grpo.py` reports to Weights & Biases when `WANDB_API_KEY` is set
> (sourced from `~/.secrets`, see INFRA.md §4a) and falls back to stdout otherwise — i.e.
> `report_to = "wandb" if os.environ.get("WANDB_API_KEY") else "none"`. The Phase-3 exit
> proof (BUILD_PLAYBOOK) is the **stdout reward trend** (increasing, non-NaN), so wandb is a
> first-class option but never a hard dependency.

## 7. Evaluation

- **Metrics:** precision, recall, F1 on flagged errors (per-type + overall); hallucination rate
  (false flags per clean bill); exact-match rule-citation accuracy.
- **Baselines:** (a) frozen base model zero-shot; (b) frozen base few-shot; (c) a frontier API
  zero-shot (the "small beats big" comparison — a bonus, not the spine).
- **The headline table:** tuned-small-model vs. those baselines on the held-out test set, scored by
  the rules engine.
- **Reproducibility:** deterministic reward → anyone re-runs `scripts/evaluate.py` and gets your
  numbers.

## 8. Open technical questions

Tracked in [`DECISIONS.md`](DECISIONS.md): exact clean:error ratio, w_fp/w_fn values, single-error vs
multi-error per bill, whether to SFT-cold-start, exact Gemma-4 vs Qwen-small student (pending a small
prior-art/benchmark check), and how realistic the synthetic bill distribution needs to be.
