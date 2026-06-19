# DATASETS — billcheck-grpo

What to download, from where, what's free, and how it feeds the pipeline.
Status: Draft v1 · 2026-06-19. **Verify the exact current-quarter file before download** — CMS
re-posts these every quarter (effective Jan 1 / Apr 1 / Jul 1 / Oct 1).

---

## 1. The reward-engine source tables (all free, public, no login)

These are the rules the reward is computed from. Download once per quarter; cache locally.

| Table | What it gives the reward | Source URL | Format |
|---|---|---|---|
| **NCCI PTP edits** (Practitioner + Hospital Outpatient) | The forbidden code pairs (col-1/col-2) + modifier indicator 0/1/9 → **unbundling** check | https://www.cms.gov/medicare/coding-billing/national-correct-coding-initiative-ncci-edits/medicare-ncci-procedure-procedure-ptp-edits | zipped `.xlsx` + `.txt`, split into CPT-range and HCPCS-Level-II (A–V) tables |
| **MUE tables** (Practitioner, Outpatient Hospital, DME) | Per-code max units → **MUE-breach** check | https://www.cms.gov/medicare/coding-billing/national-correct-coding-initiative-ncci-edits/medicare-ncci-medically-unlikely-edits-mues | zipped `.xlsx`/`.txt`, quarterly |
| **NCCI Policy Manual** (chapters) | Rationale text (for our own docs / error explanations — paraphrase, don't ship verbatim AMA) | https://www.cms.gov/files/document/01-chapter1-ncci-medicare-policy-manual-2026-final.pdf (ch.1; others alongside) | PDF |
| **HCPCS Level II code set** | Valid code-number set + **free descriptors** → **invalid-code** check + demo labels | CMS HCPCS Quarterly Update (cms.gov "HCPCS Quarterly Update" / "Alpha-Numeric HCPCS") | `.xlsx` |
| **Physician Fee Schedule (PFS)** | (Deferred to a later module) price benchmark for upcoding | CMS Physician Fee Schedule Look-Up / PFS Relative Value Files | `.csv`/`.xlsx` |
| **Medicaid NCCI edit files** (optional, broader coverage) | Additional PTP/MUE edits | https://www.cms.gov/medicare/coding-billing/ncci-medicaid/medicaid-ncci-edit-files | zipped |

> The main NCCI hub (links to all of the above):
> https://www.cms.gov/medicare/coding-billing/national-correct-coding-initiative-ncci-edits

## 2. ⚠️ The CPT licensing boundary (read LICENSING.md)

- **CPT code NUMBERS** (the 5-digit identifiers) appear throughout the public NCCI/MUE/PFS files →
  **free to use**. The reward engine needs only numbers.
- **CPT DESCRIPTOR TEXT** (the English "Office visit, established patient…") is **AMA-copyrighted** →
  **do NOT ship it** in code, dataset, or demo.
- **HCPCS Level II** codes **and their descriptors** are CMS-maintained and **free** → use these when
  you need human-readable text in the demo.
- Net: build and release on **code numbers + NCCI/MUE/validity tables + HCPCS-II descriptors**. Never
  redistribute AMA CPT descriptors.

## 3. The generated dataset (we create it — no public labeled bill corpus exists)

There is **no public corpus of labeled erroneous bills**, which is *why* we synthesize. This is an
advantage: we control ground truth exactly.

- `scripts/generate_bills.py` (to build) emits itemized bills from the UB-04 / CMS-1500 field
  structure using valid code numbers + sane units.
- Each bill is verified clean by the rules engine, then a copy gets a **known injected error**.
- Output: a HuggingFace Dataset (`<user>/billcheck-synthetic`) — train / val / test + a 200-row
  hand-audited sanity split.
- **No PHI, no real bills, fully synthetic** → no DUA, no credentialing.

## 4. Optional reference (NOT required for v1)

| Source | Use | Caveat |
|---|---|---|
| MIMIC-IV (PhysioNet) | Realistic code-distribution priors for generation | Credentialed DUA — only if you want realism; not needed for v1 |
| DRG-Sapphire repo (arXiv 2505.21908) | Nearest open RL-for-billing precedent to cite/compare | Different task (assignment, not error-detection) |

## 5. Download checklist (for the AWS box)

```
[ ] NCCI PTP edits (current quarter)        → data/cms/ncci_ptp/
[ ] MUE tables (Practitioner/OPH/DME)       → data/cms/mue/
[ ] HCPCS Level II code set                 → data/cms/hcpcs2/
[ ] NCCI Policy Manual PDFs                  → data/cms/manual/   (reference only)
[ ] (later) Physician Fee Schedule          → data/cms/pfs/      (deferred module)
```
`data/` is **git-ignored** — these tables are re-downloadable and some are large. Never commit them.
