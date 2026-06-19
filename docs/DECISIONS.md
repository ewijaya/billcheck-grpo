# DECISIONS — billcheck-grpo

Decisions log + open questions. Status: living doc · started 2026-06-19.

---

## Decided

| # | Decision | Rationale |
|---|---|---|
| D1 | **Repo name `billcheck-grpo`**, scope = M1 bill-catcher only | Names task + method; honest ("check" not "fix"); tight scope = clean reward. |
| D2 | **Reward = deterministic NCCI/MUE/validity/dup rules engine** (no LLM judge) | The whole flex: verifiable, ungameable, reproducible. |
| D3 | **v1 error taxonomy = unbundling, MUE-breach, invalid-code, duplicate only** | Each is provable by a public table. Upcoding/price/necessity deferred (need fuzzy/soft signals). |
| D4 | **Student = small open model, default Gemma-4 E4B (fallback E2B)** | Single-GPU GRPO; "tiny model" flex; task is narrow rule-following. |
| D5 | **GLM-5.2 is NOT the student** | 744B, inference-only (≥223GB at 1-bit). At most an optional synthetic-data teacher; not the reward, not the baseline. |
| D6 | **Numbers-only; never ship AMA CPT descriptor text** | Keeps the open release licensing-clean (LICENSING.md). |
| D7 | **Synthetic data, no PHI / no real bills** | No public labeled corpus exists; synthesis gives exact free ground truth and avoids DUA. |
| D8 | **Framing = research artifact, not product / not clinical** | Avoids the "already done by closed tools" objection (compete on method+openness) and the clinical-optics/liability risk. |
| D9 | **Model job = detect + localize + cite; NOT correct/rewrite, NOT binary** | Output is per-line error type + the CMS rule that proves it (clean bill → `{"flags": []}`). Correcting has no single deterministic "right answer" (drop line? add modifier? rebill?), which would break the verifiable reward and drift into coding *advice*. Detection is a *factual* statement about a public rule; correction is advice. Stay factual. |
| D9a | **`detail` field stays structured / rule-derived — never free-form NL advice** | Guardrail for D9: `detail` holds only codes/units/caps the rules engine already knows (e.g. `"units 9 > cap 3"`). Free-form prose ("you should resubmit with modifier 59…") would re-introduce an unverifiable, advisory output and silently break the deterministic reward. |

## Open questions (resolve during build)

| # | Question | When | Leaning |
|---|---|---|---|
| Q1 | Exact **clean:error ratio** | Phase 2–3 | start 50:50; tune + report (controls always/never-flag) |
| Q2 | Reward weights **w_fp vs w_fn** | Phase 3 | w_fp ≥ w_fn (false flags are worse); start 1.5 / 1.0 |
| Q3 | **One error per bill or k>1** | Phase 2 | start single-error; add multi-error once stable |
| Q4 | **SFT cold-start before GRPO?** | Phase 3 | likely yes, just for output format |
| Q5 | **E2B vs E4B vs a small Qwen/Llama** student | Phase 3 | pending a quick small-model rule-following check; Gemma-4 E4B default |
| Q6 | How **realistic** must synthetic bills be? | Phase 2 | as realistic as needed to transfer; MIMIC priors optional |
| Q7 | **Exact AWS instance** | Phase 3 | g6.xlarge (L4 24GB) start; size up only if rollouts overflow |
| Q8 | Dataset **license** (CC0 vs CC-BY) | Phase 5 | CC-BY-4.0 likely (synthetic, no AMA text) |

## ⚠️ Blocking gates (must clear before the relevant step)

| # | Gate | Blocks | Status |
|---|---|---|---|
| B1 | **LICENSE copyright owner confirmed** (StemRIM vs personal — built on company time/equipment?) | any **public release** | ☐ open |
| B2 | **Trust-move note to Tamai delivered** (boundary: public-data methods only, nothing pipeline-linked) | making the repo **public** | ☐ open |
| B3 | **Re-check arXiv for new RLVR-billing prior art**; cite DRG-Sapphire (2505.21908) | the **write-up / novelty claim** | ☐ open |

> Repo is created **private**; B1/B2 must clear before it ever goes public.
