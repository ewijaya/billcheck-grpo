# LICENSING — billcheck-grpo

The one boundary that, if crossed, breaks the "open release" of this project. Read before adding any
data or descriptor text. Status: Draft v1 · 2026-06-19.

---

## The rule, in one line

**Use CPT/HCPCS code _numbers_ freely; never redistribute AMA CPT _descriptor text_.**

## Why

- **CPT (HCPCS Level I)** codes — the 5-digit numerics — and especially their **descriptor text** are
  **© American Medical Association, all rights reserved.** Redistributing the descriptor strings
  requires an AMA license.
- **CPT code NUMBERS themselves** appear throughout public CMS files (NCCI, MUE, PFS, LCDs). Using the
  *numbers* is standard and not the licensed asset — the descriptor *text* is.
- **HCPCS Level II** codes **and their descriptors** are CMS-maintained and **free** to use and
  redistribute.

## What this means for each artifact

| Artifact | Allowed | Not allowed |
|---|---|---|
| Reward engine | CPT/HCPCS **numbers**, NCCI/MUE/validity tables | — (it never needs descriptor text) |
| Synthetic dataset | code **numbers**, units, dates, charges; HCPCS-II descriptors | AMA CPT descriptor strings |
| Model I/O | reads/emits code **numbers** + rule tags | should not depend on AMA descriptor text |
| Demo | code number + the **rule** it violates; HCPCS-II descriptors for readability | displaying AMA CPT descriptors |
| Docs | paraphrased rule rationale | verbatim AMA manual/descriptor text |

## Enforcement (build it in, don't retrofit)

- The bill generator emits **numbers only** by construction — there is no field that holds AMA
  descriptor text. ✅ structurally clean.
- If human-readable text is ever needed (demo), pull from the **free HCPCS Level II** descriptors, or
  generate a neutral paraphrase — never the AMA CPT string.
- **CI/pre-commit check (to add):** scan staged files for known AMA descriptor patterns; block commit.
- Because the constraint is enforced at generation time, **git history stays clean** — no need to ever
  scrub AMA text out later.

## The reward engine is licensing-clean by design

The entire verifiable reward operates on: *is code A + code B a forbidden NCCI pair? is the unit count
over the MUE cap? is this code number valid? is this line a duplicate?* — **all answerable from public
tables using numbers only.** Zero AMA-copyright surface. This is a feature, not a constraint: it's
exactly why the project can be fully open.

## Code license (the repo itself)

- Intended: **MIT** for the code.
- ⚠️ **Open item (see DECISIONS.md):** confirm the copyright holder. If any of this was built on
  StemRIM time/equipment, copyright may belong to StemRIM, not the author — resolve before public
  release. Same IP-ownership question as the preprint matter.

## Data licenses to honor

- CMS files: public domain / U.S. Government work — free to use; attribute as good practice.
- HCPCS Level II: CMS, free.
- Generated dataset: your license (e.g. CC-BY or CC0), since it's synthetic and contains no AMA text.
