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

✅ **Phases 0–4 done** (reward engine, synthetic data, SFT cold-start, GRPO training, benchmark).
The core result is in: a **4B model fine-tuned with GRPO against the rules engine beats a frontier
model on precision by 3.4× and on hallucination by 50×.** Release polish (Phase 5) is next.
See [`docs/ROADMAP.md`](docs/ROADMAP.md).

## Results

Held-out test set (100 synthetic bills, 62 injected errors, 49 clean), every output scored by the
deterministic CMS rules engine. **Precision** and **hallucination** (false flags per clean bill) are
the numbers that matter — false flags are the trust-breaker.

| model | precision | recall | F1 | hallucination ↓ |
|---|---|---|---|---|
| base Gemma-3-4B (zero-shot) | 0.06 | 0.05 | 0.054 | 0.37 |
| Claude Sonnet 4.6 (zero-shot) [^frontier] | 0.28 | 0.63 | 0.384 | 1.00 |
| GPT-5.5 (zero-shot, n=30) [^frontier][^slice] | 0.35 | 0.58 | 0.438 | 0.58 |
| + SFT cold-start | 0.78 | 0.65 | 0.708 | 0.12 |
| **+ GRPO (ours, 4B)** | **0.95** | 0.61 | **0.745** | **0.02** |

[^frontier]: Frontier baselines run zero-shot on the same prompt, scored by the same engine.
Exact builds: **Claude Sonnet 4.6** (`claude-sonnet-4-6`, via Claude Code CLI 2.1.185) and
**OpenAI GPT-5.5** (`gpt-5.5`, via codex-cli 0.130.0, web search disabled so it's a pure
zero-shot call). The `sonnet`/`gpt-5.5` aliases track the current default — pass the exact id to
reproduce after a model bump. Per-bill prompts + responses are archived under
[`results/`](results/) so the frontier rows are auditable without a subscription.
**Claude Opus 4.8 was excluded:** in headless CLI mode it returns explanatory prose rather
than the bare `{"flags": [...]}` contract — even with `--json-schema` — so its score would be
a format artifact, not a reasoning comparison. (That two strong models comply zero-shot and a
third resists strict structured output is itself a finding, not a gap we hide.)

[^slice]: GPT-5.5 was scored on the first **30** of the 100 test bills (`--limit 30`) — its
`codex exec` calls are slow (~2 min/bill with heavy reasoning), so this is a representative slice,
not the full set. All other rows use the full 100-bill test split.

**The small model wins where it counts.** The fine-tuned 4B reaches **0.95 precision** with **0.02
false flags per clean bill** — vs **0.28** precision / ~1 false flag for Claude Sonnet 4.6 and
**0.35** / ~0.6 for GPT-5.5. Both frontier models have decent recall but flood false positives (the
failure mode this project targets) — typically over-flagging `mue_breach`, since they can't see the
actual MUE caps. GRPO against the verifiable reward trades a little recall for a lot of precision,
exactly as the reward's `w_fp ≥ w_fn` shaping intends. Per-type, `duplicate` is perfect
(P/R/F1 = 1.0) and `unbundling`/`mue_breach` reach precision 1.0.

> Reproduce: `python scripts/evaluate.py --base-path out/billcheck-sft-merged --adapter
> out/billcheck-sft-grpo --compare --split test`. Frontier baselines via
> `scripts/baseline_claude.py --provider {claude,codex}`. Numbers are deterministic (greedy decode).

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
├── src/billcheck_reward/      ← the rules-engine reward library (engine, reward, tables)
├── scripts/                   ← data gen, SFT, merge, GRPO, eval, frontier baselines
└── data/                      ← downloaded CMS tables + generated bills (git-ignored)
```

## Quickstart

```bash
# 1. Download public CMS rule tables (see docs/DATASETS.md)
python scripts/download_cms_tables.py

# 2. Generate the synthetic bill dataset (clean + error-injected)
python scripts/generate_bills.py --n 50000 --clean-ratio 0.5

# 3a. SFT cold-start — teach the model to emit the flag JSON (the GRPO unlock)
python scripts/sft_coldstart.py --model e4b --epochs 2 --out out/billcheck-sft

# 3b. Merge the SFT LoRA into a standalone base for the GRPO handoff
python scripts/merge_sft.py --adapter out/billcheck-sft --out out/billcheck-sft-merged

# 3c. GRPO fine-tune on top of the cold-started policy (reward = the rules engine)
python scripts/train_grpo.py --model e4b --resume-adapter out/billcheck-sft-merged \
    --max-steps 300 --out out/billcheck-sft-grpo

# 4. Evaluate (deterministic) against the rules engine
python scripts/evaluate.py --base-path out/billcheck-sft-merged \
    --adapter out/billcheck-sft-grpo --compare --split test
# Frontier baselines (run on your own Claude / OpenAI subscription, no API cost):
python scripts/baseline_claude.py --provider claude --model sonnet --split test
python scripts/baseline_claude.py --provider codex  --model gpt-5.5 --split test
```

> **Why SFT first?** A frozen base never emits a correct flag, so GRPO has nothing to reinforce and
> collapses to "flag nothing." SFT seeds the detection behaviour; GRPO then sharpens precision/recall
> on top. See [`docs/ROADMAP.md`](docs/ROADMAP.md) Phase 3.

## Build / deploy target

Developed locally, **trained on AWS GPU** (see [`docs/INFRA.md`](docs/INFRA.md)). Intended to be
cloned onto an AWS instance for the training run.

## License

See [`LICENSE`](LICENSE) and [`docs/LICENSING.md`](docs/LICENSING.md). Code: MIT (pending ownership
confirmation — see DECISIONS.md). **No AMA CPT descriptor text is included or distributed.**
