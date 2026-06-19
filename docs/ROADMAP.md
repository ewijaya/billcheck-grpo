# ROADMAP — billcheck-grpo

Phased build plan. Status: Draft v1 · 2026-06-19. Each phase ends in something verifiable.

---

## Phase 0 — Planning (✅ this commit)
Repo scaffold + all planning docs (README, PRD, SPEC, DELIVERABLES, DATASETS, INFRA, LICENSING,
DECISIONS, BUILD_PLAYBOOK). No code yet.

## Phase 0.5 — Setup + acquire inputs (do first on a fresh box)
- Env setup (clone, venv, deps) per INFRA.md.
- `download_cms_tables.py`: fetch current-quarter NCCI PTP + MUE + HCPCS-II into `data/cms/`.
- (Optional) pre-fetch the Gemma-4 base model so Phase 3 doesn't stall mid-train.
- **Exit:** `data/cms/` holds the rule tables (git-ignored). See BUILD_PLAYBOOK Phase 0.5.

## Phase 1 — The reward engine (the core; build first)
- Parse NCCI PTP + MUE + HCPCS-II tables into fast lookups.
- Implement `score(bill, flags)` per SPEC §3 (deterministic, numbers-only).
- Unit tests on hand-constructed bills (known violations).
- **Exit:** `billcheck_reward` passes the 200-bill hand-audited sanity set.

## Phase 2 — Synthetic data
- `generate_bills.py`: valid bills → verify clean → inject known errors → label for free.
- Tune the clean:error mix; produce train/val/test + sanity splits.
- Publish dataset to HuggingFace.
- **Exit:** a reproducible-from-seed dataset; distribution sanity-checked.

## Phase 3 — Training (on AWS)
- Optional SFT cold-start for output format.
- Unsloth GRPO with the Phase-1 reward; start Gemma-4 E2B/E4B on a single GPU.
- Tune reward weights (w_fp/w_fn) and clean:error ratio against the always-flag/never-flag failure
  modes.
- **Exit:** GRPO model > base model on held-out F1.

## Phase 4 — Evaluation + benchmark
- `evaluate.py`: precision/recall/F1 + hallucination rate + rule-citation accuracy.
- Baselines: frozen base (0-shot, few-shot) + a frontier API (0-shot).
- Produce the headline results table.
- **Exit:** reproducible benchmark table; "small ≥ frontier on precision" if it lands.

## Phase 5 — Release artifacts
- Model weights + card (with disclaimer) to HF.
- Clean README, requirements pinned, one-command repro.
- **Exit:** a stranger reproduces the benchmark from scratch.

## Phase 6 — Demo + amplification (optional)
- HF Space / small web app (synthetic bills, disclaimer, shows code + violated rule).
- Method write-up (blog / arXiv tech-report) + 60-sec clip.
- **Exit:** shareable surface live.

---

## Gating reminders (do these at the right moment, not after)
- **Before Phase 3 trains anything public-bound / before any public release:** trust-move note to
  Tamai; resolve LICENSE ownership (DECISIONS.md).
- **Throughout:** numbers-only / no AMA descriptor text (LICENSING.md); personal identity, fresh
  history, no StemRIM linkage; research-artifact disclaimer on weights + demo.
- **Before release:** re-check arXiv for new RLVR-billing prior art; cite DRG-Sapphire (2505.21908).
