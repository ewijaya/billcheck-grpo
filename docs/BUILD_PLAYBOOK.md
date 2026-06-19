# BUILD PLAYBOOK — billcheck-grpo

The phase-by-phase build plan, with a copy-paste **`/goal`** condition for each phase and notes on
where a **dynamic workflow** helps. Status: Draft v1 · 2026-06-19.

> **Run context:** you'll drive this with `/goal` under `tmux` on the build box. Recommended:
> turn on **auto mode** (`/goal` removes per-*turn* prompts; auto mode removes per-*tool* prompts —
> together they run unattended). Pre-add the shell commands the agents need to your allowlist so a
> long run doesn't stall on a permission prompt.

---

## ⚠️ Two things about `/goal` that shape every prompt below

1. **The evaluator can't run commands or read files.** A small fast model (Haiku) checks your
   condition against **only what's already in the transcript**. So every condition must be something
   Claude *demonstrates in its output*. Phrase as *"do X, and the transcript shows `<proof>`"* —
   e.g. *"`pytest -q` is run and its output shows 0 failures."* A condition like "the code is correct"
   is unverifiable; "pytest exits 0 and the output is shown" is.
2. **Bound the runtime.** Each condition ends with `…or stop after N turns` so a stuck phase returns
   control to you instead of looping forever.

**Are the 4 phases from the chat the whole project?** No — that was a "where do I run it" summary
(it covered only Planning→Training). The complete project is **7 phases (0–6)** below. Phases 4–6
(eval, release, demo) are not optional polish: **the benchmark in Phase 4 is the deliverable that
proves the model works.**

---

## Phase 0 — Planning ✅ DONE
Repo scaffold + all planning docs. No `/goal` needed. (This file is part of it.)

---

## Phase 0.5 — Setup + acquire inputs (CPU) 📥 do this FIRST on a fresh box

**What:** the env, the CMS rule tables, and (optionally) the base model — the inputs Phase 1 parses
and Phase 3 trains. Without this, Phase 1 has no tables to parse and Phase 3 stalls on a model fetch.

**Two sub-steps:**

**0.5a — environment** (per `docs/INFRA.md §4`): clone, venv, `pip install -r requirements.txt`,
confirm Python + (on the GPU box) `torch.cuda` sees the GPU. Mostly shell; usually faster to just run
the `INFRA.md` block by hand than to `/goal` it.

**0.5b — download the CMS tables** (`scripts/download_cms_tables.py`, per `docs/DATASETS.md`):

**`/goal` condition (copy-paste):**
```
/goal Build scripts/download_cms_tables.py per docs/DATASETS.md and fetch the current-quarter CMS rule tables into data/cms/. Done when: (a) the script downloads NCCI PTP edits (Practitioner + Outpatient Hospital), the MUE tables (Practitioner/Outpatient/DME), and the HCPCS Level II code set into data/cms/{ncci_ptp,mue,hcpcs2}/; (b) it unzips and confirms each expected file exists; (c) running `python scripts/download_cms_tables.py` then `ls -R data/cms` is shown in the transcript with the expected files present and non-empty. Constraint: data/ stays git-ignored (never commit the tables); no AMA descriptor text is redistributed (HCPCS-II descriptors are fine, CMS-public). Stop after 15 turns and report missing files if any.
```

> ⚠️ CMS re-posts these every quarter (Jan 1 / Apr 1 / Jul 1 / Oct 1) — the script should target the
> **current** quarter's files, not a hard-coded stale URL. See `docs/DATASETS.md §1` for the landing
> pages. The Physician Fee Schedule (PFS) is **not** needed for v1 (it's for the deferred upcoding
> module) — skip it.

**Base model:** the Gemma-4 student is fetched in **Phase 3** by the training script (Unsloth/HF pulls
it on first use). On a quota-limited or offline GPU box, pre-fetch it deliberately instead:
```
# optional pre-fetch so Phase 3 doesn't stall mid-train:
huggingface-cli download unsloth/gemma-4-e4b   # confirm exact tag at build time
```
(Confirm the exact HF id when you reach Phase 3 — model tags change; `docs/SPEC.md §6` notes this.)

**Exit proof:** `ls -R data/cms` showing the NCCI/MUE/HCPCS-II files present and non-empty.

---

## Phase 1 — Reward engine (CPU) 🧠 the core; build first

**What:** parse the CMS NCCI/MUE/HCPCS-II tables into fast lookups and implement
`score(bill, flags)` per `docs/SPEC.md §3` — deterministic, **code-numbers only**.

**`/goal` condition (copy-paste):**
```
/goal Implement the deterministic reward engine in src/billcheck_reward per docs/SPEC.md section 3 and docs/LICENSING.md. Done when: (a) it parses the CMS NCCI PTP + MUE + HCPCS-Level-II tables into lookups; (b) score(bill, flags) returns the SPEC reward (true/false positives, false negatives, rule-citation, format gate); (c) it uses CPT/HCPCS code NUMBERS only, never AMA descriptor text; (d) a pytest suite covers unbundling, MUE-breach, invalid-code, duplicate, and clean-bill cases, and running `pytest -q` shows 0 failures with the output pasted in the transcript. Constraint: do not touch docs/. Stop after 25 turns and report if not met.
```

**Why a workflow is NOT needed here:** single coherent module, one context can hold it. Plain
`/goal` is the right tool.

**Exit proof in transcript:** `pytest -q` output showing 0 failures.

---

## Phase 2 — Synthetic data (CPU)

**What:** `scripts/generate_bills.py` — emit valid bills → verify clean via the Phase-1 engine →
inject *known* errors → label for free. Produce train/val/test + a 200-row hand-audit sanity split.

**`/goal` condition:**
```
/goal Build scripts/generate_bills.py per docs/SPEC.md section 4 and docs/DATASETS.md section 3. Done when: (a) it generates itemized bills (UB-04/CMS-1500 fields) using valid HCPCS/CPT code NUMBERS only; (b) each bill is verified clean by src/billcheck_reward, then a copy gets one or more KNOWN injected errors with free ground-truth labels; (c) it writes train/val/test JSONL plus a 200-row sanity split with a configurable clean:error ratio (default 50:50); (d) running `python scripts/generate_bills.py --n 1000 --seed 0` then a stats script prints counts and the clean:error ratio, and that output is shown in the transcript and matches the requested ratio within 2 percent. Constraint: no AMA descriptor text in any output row; data/ stays git-ignored. Stop after 25 turns and report if not met.
```

**Possible workflow:** if you want the synthetic bills to be *realistic* (varied specialties, code
co-occurrence priors), a small dynamic workflow can fan out agents to mine code-frequency priors
from public sources in parallel — optional, only if naive generation transfers poorly (DECISIONS Q6).

**Exit proof:** the stats output showing counts + ratio.

---

## Phase 3 — GRPO training (AWS GPU — `g6.xlarge` start) 🔥 the only GPU phase

**What:** (optional SFT cold-start for format →) Unsloth GRPO with the Phase-1 reward. Start
Gemma-4 E2B/E4B on a single GPU. Tune `w_fp/w_fn` and clean:error vs the always/never-flag failure
modes.

**`/goal` condition:**
```
/goal Implement scripts/train_grpo.py using Unsloth GRPO with the src/billcheck_reward reward, per docs/SPEC.md sections 5-6, and run a short smoke train. Done when: (a) it loads the small student model (Gemma-4 E4B or E2B), wires score() as the GRPO reward, and trains on the Phase-2 dataset; (b) it logs reward/mean, TP/FP/FN and KL per step to Weights & Biases when WANDB_API_KEY is set (report_to="wandb" if os.environ.get("WANDB_API_KEY") else "none"), falling back to stdout otherwise; (c) a smoke run of ~50 steps completes and the transcript shows the reward/mean increasing from the first logged steps to the last (not flat, not NaN); (d) a checkpoint is written to out/. Constraint: single GPU; source ~/.secrets so WANDB_API_KEY is available; do not commit weights or data. Stop after 20 turns and report the reward curve (and the wandb run URL if logged) if not met.
```

> ⚠️ This is the phase that needs the GPU box. Phases 1–2 should be **done and committed first**
> (on CPU/laptop) so you only pay for GPU time once there's something to train.

> **Logging (SPEC §6):** `source ~/.secrets` first so `WANDB_API_KEY` is set — training then
> reports reward/mean, TP/FP/FN and KL to wandb. With no key it falls back to stdout; the exit
> proof below works either way.

**Exit proof:** the logged reward trend (increasing, non-NaN) over the smoke run — in the wandb
run if `WANDB_API_KEY` is set, else in stdout.

---

## Phase 4 — Eval + benchmark (GPU for inference, then CPU) 📊 the deliverable

**What:** `scripts/evaluate.py` — precision/recall/F1 + hallucination rate + rule-citation accuracy.
Baselines: frozen base (0-shot, few-shot) + a frontier API (0-shot). Produce the headline table.

**`/goal` condition:**
```
/goal Build scripts/evaluate.py per docs/SPEC.md section 7 and produce the headline benchmark table. Done when: (a) it computes precision, recall, F1, hallucination-rate (false flags on clean bills), and rule-citation accuracy on the held-out test set, scored by src/billcheck_reward; (b) it evaluates the trained model AND a frozen-base 0-shot baseline; (c) running `python scripts/evaluate.py` prints a results table comparing them, and that table is shown in the transcript with the trained model beating base on F1. Stop after 20 turns and report the table if not met.
```

**Workflow fits well here (optional):** a dynamic workflow can run the **multiple baselines in
parallel** (frozen-base 0-shot, base few-shot, frontier-API 0-shot) as separate agents and collect
their numbers into one table — genuinely faster than sequential, and the kind of "fan out, collect,
synthesize" job workflows are for. Trigger with: `ultracode: run all eval baselines in parallel and
assemble the benchmark table`.

**Exit proof:** the benchmark table, trained > base on F1.

---

## Phase 5 — Release artifacts

**What:** model card (+ disclaimer), pinned requirements, one-command repro, push weights+dataset to
HF. **Gated:** clear B1 (ownership) + B2 (Tamai note) in DECISIONS.md *before* anything public.

**`/goal` condition:**
```
/goal Prepare the release artifacts per docs/DELIVERABLES.md. Done when: (a) a MODEL_CARD.md exists stating task, metrics from Phase 4, limitations, and the "research artifact, not for clinical use" disclaimer; (b) requirements are pinned (requirements.lock.txt from the working env); (c) README quickstart commands are verified to match the actual script names and shown to run without error in a dry check; (d) a RELEASE_CHECKLIST.md lists the public-release gates B1 (license owner confirmed) and B2 (Tamai trust-move sent) as explicit unchecked items. Constraint: do NOT publish anything or flip the repo public — only prepare. Stop after 15 turns.
```

> **Do not let a goal flip the repo public.** The condition above explicitly forbids publishing;
> B1/B2 are human gates you clear yourself.

**Exit proof:** the files exist; the release checklist shows B1/B2 still gating.

---

## Phase 6 — Demo + write-up (optional, amplification)

**What:** HF Space / small app (synthetic bills, disclaimer, shows code + violated rule); method
write-up + 60-sec clip.

**`/goal` condition (demo):**
```
/goal Build a minimal demo app per docs/DELIVERABLES.md item 5: paste a synthetic bill, show the flagged errors with the CMS rule each violates, with the research-artifact disclaimer visible. Done when: the app runs locally, a sample bill produces flagged output, and the transcript shows the command starting the app plus the sample output. Constraint: synthetic/example bills only; no real PHI; no AMA descriptor text. Stop after 20 turns.
```

**Write-up** is better done conversationally (or with the `paper`/blog skills) than via `/goal` —
it's a judgment artifact, not a verifiable end-state.

---

## Quick reference — the goal-able phases

| Phase | Where | GPU | One-line goal directive |
|---|---|---|---|
| 0.5 Setup + acquire | CPU | no | env + download CMS tables to data/cms (base model pre-fetch optional) |
| 1 Reward engine | CPU | no | reward engine + pytest green |
| 2 Synthetic data | CPU | no | generator + stats matching target ratio |
| 3 GRPO training | AWS GPU | **yes** | train script + reward curve rising on smoke run |
| 4 Eval/benchmark | GPU→CPU | infer | benchmark table, trained > base on F1 |
| 5 Release prep | CPU | no | model card + pinned reqs + release checklist (no publish) |
| 6 Demo | CPU | no | demo app runs on a sample bill |

## Operating notes for `/goal` under tmux

- **One goal per session.** Run them **sequentially**, phase by phase — set Phase 1's goal, let it
  finish, verify, then set Phase 2's. Don't stack.
- **Auto mode + allowlist** so unattended turns don't stall (pre-allow `pytest`, `python`, `pip`,
  `git`). `tmux` keeps the session alive if your SSH drops; a goal active at session end is restored
  on `--resume` (but turn/token counters reset).
- **Bound every goal** with `…stop after N turns` (already in each condition) so a stuck phase hands
  control back.
- **Workflows are session-scoped and resumable within the same session**, but a workflow does **not**
  survive exiting Claude Code — so run a workflow-backed phase (4) in one sitting.
- **Cost:** Phase 3/4 on the GPU box is where money is spent. Do 1–2 on CPU first; smoke-test small
  before a full train.
