# DELIVERABLES — billcheck-grpo

Status: Draft v1 · 2026-06-19. Each row is one shippable artifact with an acceptance criterion.

---

## The manifest (build order is top-to-bottom)

| # | Deliverable | Form | Acceptance criterion | Audience |
|---|---|---|---|---|
| 1 | **Reward engine** `billcheck_reward` | Python lib (`src/`) | `score(bill, flags)` is deterministic; agrees with hand-audited ground truth on the 200-bill sanity set; code-numbers-only (no AMA text). | ML peers |
| 2 | **Synthetic bill generator + dataset** | `scripts/generate_bills.py` + HF Dataset | Generates clean + error-injected bills with free ground-truth labels; reproducible from a seed; published to HF. | ML peers, reproducibility |
| 3 | **Model weights + model card** | HF Model repo | Downloadable checkpoint; card states task, metrics, limitations, "research artifact" disclaimer. | Recruiters, peers |
| 4 | **Benchmark + results table** | test set + `scripts/evaluate.py` | One-command eval reproduces the headline table (tuned vs. base vs. frontier), scored by the rules engine. | Recruiters, peers |
| 5 | **Live demo** | HF Space / small web app | Paste a (synthetic/example) bill → flagged errors + the CMS rule each violates; carries disclaimer. | Non-tech hires, partners |
| 6 | **GitHub repo** (this) | public repo | Wraps 1–4; clean README; reproducibility receipts; fresh history; personal identity, no StemRIM. | Everyone |
| 7 | **Write-up + 60-sec clip** | blog / arXiv tech-report + video | On *method* (the verifiable reward), never company anything. | Reach / amplification |

## Tiers

- **Minimum-viable showcase:** 1 + 2 + 3 + 4 + 6 — fully self-verifying; the genuine "frontier ML done
  rigorously" proof.
- **Full shareable:** add 5 (the demo).
- **Reach:** add 7 (write-up + clip).

## Cross-cutting acceptance gates (apply to every public artifact)

- [ ] **Licensing-clean:** no AMA CPT descriptor text anywhere in code, data, demo, or git history.
- [ ] **Disclaimer present:** "research artifact, not for clinical/billing use" on model card + demo.
- [ ] **No StemRIM linkage:** personal name only; fresh git history; no employer affiliation.
- [ ] **Trust-move done:** boundary note to Tamai delivered *before* anything goes public.
- [ ] **Ownership resolved:** LICENSE copyright holder confirmed (see DECISIONS.md).

## What "done" looks like (v1)

A stranger can: download the dataset, download the weights, run `scripts/evaluate.py`, and reproduce
the headline benchmark table showing the small GRPO model beats its base (and ideally a frontier API)
on precision/recall over provable billing errors — with every flag traceable to a public CMS rule.
