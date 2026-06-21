# Release Checklist — billcheck-grpo

Phase 5 gate. **The repo stays PRIVATE until both blocking gates below clear.** This file is a
pre-flight list, not an authorization — nothing here publishes anything.

## 🚫 Blocking gates (must clear before ANY public release)

These are the hard stops from [`docs/DECISIONS.md`](docs/DECISIONS.md). Both are **open**.

- [ ] **B1 — LICENSE copyright owner confirmed.** Resolve whether the work is personal vs.
  StemRIM-owned (built on company time/equipment?). `LICENSE` currently reads
  "Copyright (c) 2026 Edward Wijaya" (MIT) — confirm that is correct before relying on it publicly.
- [ ] **B2 — Trust-move note to Tamai-sensei delivered.** Boundary note: public-data methods only,
  nothing pipeline-/company-linked. Must be sent **before the repo goes public**.

> ⚠️ Do not flip the GitHub repo to public, push to HuggingFace, or share links until **both** of
> the above are checked.

## ✅ Prepared (done in Phase 5 prep — reversible, nothing published)

- [x] `MODEL_CARD.md` — task, metrics, limitations, research-artifact disclaimer.
- [x] `requirements.lock.txt` — pinned from the working env (`pip freeze`).
- [x] README results table + pinned frontier model IDs + auditable `results/` artifacts.
- [x] README quickstart commands verified against actual script names/flags.
- [x] Disclaimers present on README and MODEL_CARD.

## ☐ Remaining release work (safe to do; none of it publishes)

- [ ] One-command repro wrapper (`make repro` / `run_all.sh`) for the SFT→merge→GRPO→eval pipeline.
- [ ] Copy the trained adapter `out/billcheck-sft-grpo/adapter_model.safetensors` (119 MB) off the
  GPU box to durable storage (S3 / staging) — it is git-ignored and the irreplaceable training output.
- [ ] Final licensing scan: confirm **no AMA CPT descriptor text** anywhere in code, data, results,
  or git history (`docs/LICENSING.md`).
- [ ] Final identity scan: personal name only, **no StemRIM linkage**, fresh history.

## ☐ Publish steps (DO ONLY after B1 + B2 are checked)

- [ ] Upload LoRA adapter + `MODEL_CARD.md` to a HuggingFace **model** repo (disclaimer in the card).
- [ ] Upload the synthetic dataset to a HuggingFace **dataset** repo (license per DECISIONS Q8).
- [ ] Flip the GitHub repo public.
- [ ] (Optional, "reach" tier) demo Space + method write-up.

---

_Acceptance gates also tracked in [`docs/DELIVERABLES.md`](docs/DELIVERABLES.md) §"Cross-cutting
acceptance gates"._
