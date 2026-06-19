# billcheck-grpo

**A small open LLM, trained with GRPO against a deterministic medical-billing rules engine, that
flags _provable_ errors in itemized medical bills — and proves each flag against a public CMS rule.**

> ⚠️ **Research artifact — NOT for clinical, billing, or production use.** Outputs are checked
> against public CMS rule tables for research purposes only. Do not use to make real billing,
> payment, or medical decisions.

---

## The one-liner

Healthcare billing runs on **published rule tables** (CMS NCCI bundling edits, MUE unit caps, code
validity) that LLMs get wrong. `billcheck-grpo` turns those tables into a **free, deterministic,
verifiable reward** and uses GRPO to train a *small* model to flag only the errors a public rule can
prove — duplicates, illegal unbundling, unit-limit breaches, invalid codes.

The flex is the method: **no LLM judge, no human labels** — a government rules engine grades every
output, so every claim in the demo is independently checkable by a stranger.

## Why it's interesting (and what it is NOT)

- ✅ **Verifiable reward, not a soft judge.** The reward is a Python rules engine over public CMS
  tables. Ungameable, reproducible.
- ✅ **Small-model flex.** A ~2–4B model fine-tuned on a single GPU, doing a task frontier models
  flub.
- ✅ **Open release.** Weights + reward harness + synthetic dataset + benchmark, all reproducible.
- ✅ **Licensing-clean by construction.** Operates on CPT/HCPCS **code numbers only** — never ships
  AMA-copyrighted CPT descriptor text. (See [`docs/LICENSING.md`](docs/LICENSING.md).)
- ❌ **Not a product, not a bill app, not clinical advice.** Closed consumer bill-analyzers already
  exist; the contribution here is the **open model + verifiable-rules-engine reward**, not a service.

## Status

🚧 **Pre-implementation.** This repo currently contains the full planning set (PRD, spec,
deliverables, infra, datasets). Code lands next. See [`docs/ROADMAP.md`](docs/ROADMAP.md).

## Repository layout

```
billcheck-grpo/
├── README.md                  ← you are here
├── docs/
│   ├── PRD.md                 ← product/research requirements (what & why)
│   ├── SPEC.md                ← technical spec (reward fn, data, GRPO config, eval)
│   ├── DELIVERABLES.md        ← the shippable artifacts + acceptance criteria
│   ├── DATASETS.md            ← every public source + download instructions
│   ├── INFRA.md               ← AWS instance sizing + setup
│   ├── ROADMAP.md             ← phased build plan
│   ├── BUILD_PLAYBOOK.md      ← per-phase /goal prompts + where workflows help
│   ├── LICENSING.md           ← the CPT/AMA boundary (critical)
│   └── DECISIONS.md           ← open questions + decisions log
├── src/billcheck_reward/      ← the rules-engine reward library (to build)
├── scripts/                   ← data gen, training, eval entrypoints (to build)
└── data/                      ← downloaded CMS tables + generated bills (git-ignored)
```

## Quickstart (once code exists — placeholder)

```bash
# 1. Download public CMS rule tables (see docs/DATASETS.md)
python scripts/download_cms_tables.py

# 2. Generate the synthetic bill dataset (clean + error-injected)
python scripts/generate_bills.py --n 50000 --clean-ratio 0.5

# 3. GRPO fine-tune (see docs/SPEC.md for config)
python scripts/train_grpo.py --config configs/gemma4-e4b.yaml

# 4. Evaluate against the rules engine + baselines
python scripts/evaluate.py --model out/billcheck-gemma4-e4b
```

## Build / deploy target

Developed locally, **trained on AWS GPU** (see [`docs/INFRA.md`](docs/INFRA.md)). Intended to be
cloned onto an AWS instance for the training run.

## License

See [`LICENSE`](LICENSE) and [`docs/LICENSING.md`](docs/LICENSING.md). Code: MIT (pending ownership
confirmation — see DECISIONS.md). **No AMA CPT descriptor text is included or distributed.**
