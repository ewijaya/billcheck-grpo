# PRD — billcheck-grpo

**Product / Research Requirements Document**
Status: Draft v1 · Owner: Edward Wijaya · Created: 2026-06-19

---

## 1. Problem

Medical bills routinely contain **objectively provable** errors — the same procedure charged twice,
two procedure codes billed together that the government's rules say may never be paired, a quantity
that exceeds the published "medically unlikely" limit, or a code that simply doesn't exist. These are
not judgment calls; a public rule table settles each one.

General-purpose LLMs are unreliable at catching them: they hallucinate violations that aren't real,
miss real ones, and can't cite the governing rule. The reason is structural — the rules live in large
lookup tables, and the model has no grounded signal telling it which flags are *true*.

## 2. What we're building

An open, small language model fine-tuned with **GRPO** whose reward is a **deterministic rules engine**
built from public CMS tables. The model takes an itemized bill (as text) and outputs a structured list
of **provable** errors, each tagged with the rule it violates. The rules engine grades every output at
training time, so the model learns to flag *only* what a public rule can confirm.

## 3. Goals & non-goals

### Goals
- G1. A reward function that, given a bill + the model's flagged errors, returns a verifiable score
  using only public CMS rule tables (NCCI PTP, MUE, code validity, exact-duplicate).
- G2. A small (~2–4B) open model GRPO-trained against G1 that beats its own base model and a
  frontier API baseline on **precision** (few false flags) and **recall** (few missed errors) over a
  held-out test set.
- G3. A fully reproducible release: weights, reward harness, synthetic dataset, benchmark, eval script.
- G4. Zero AMA-copyright exposure (code-numbers-only) and zero StemRIM linkage.

### Non-goals
- N1. **Not** a consumer product or a "fix my bill" service (closed tools already exist).
- N2. **Not** clinical decision support — it never reasons about diagnosis, mechanism, or treatment.
- N3. **Not** price/upcoding judgment in v1 (that needs a *fuzzy* fee-schedule benchmark → soft
  reward → out of scope; revisit as a clearly-labeled separate module later).
- N4. **Not** real PHI or real patient bills — synthetic data only.

## 4. Users / audience (this is a portfolio + research artifact)

| Audience | What they get from it |
|---|---|
| ML peers / researchers | A clean **verifiable-reward RL** recipe with a real-world rules engine; reproducible benchmark. |
| Recruiters / hiring managers | Evidence of frontier ML done rigorously (reward design, GRPO, open release). |
| Health-AI / RCM people | A demonstrated open approach to provable billing-error detection. |

## 5. The error taxonomy (v1 scope — all deterministically provable)

| Error type | Rule source | Verifiable? |
|---|---|---|
| **Unbundling** (illegal code pair) | CMS NCCI PTP edits (+ modifier indicator 0/1/9) | ✅ exact table lookup |
| **MUE breach** (units over cap) | CMS MUE tables (Practitioner / Outpatient / DME) | ✅ unit ≤ cap lookup |
| **Invalid code** | HCPCS/CPT code-number validity set | ✅ membership test |
| **Exact duplicate line** | Deterministic dedupe rule | ✅ exact match |

**Explicitly deferred:** upcoding, price-too-high, medical-necessity, modifier-appropriateness beyond
the PTP indicator — all require fuzzy or semantic judgment (soft reward) and are out of v1.

## 6. Success criteria

- S1. Reward engine agrees with hand-checked ground truth on a 200-bill audit set (sanity check).
- S2. GRPO model > base model on F1 over the held-out test set (the core result).
- S3. GRPO model ≥ a frontier API zero-shot baseline on precision (the "small beats big" flex).
- S4. Released artifacts let a stranger reproduce S2 from scratch with one command.
- S5. Hallucination rate (false flags on clean bills) below a target threshold (set in SPEC).

## 7. Key risks

- R1. **"Already done" objection** — closed consumer tools exist. *Mitigation:* the contribution is
  the **open model + verifiable rules-engine reward**, not the product. Frame relentlessly as method.
- R2. **AMA licensing** — CPT *descriptor text* is copyrighted. *Mitigation:* code-numbers-only,
  enforced in the data generator. See LICENSING.md.
- R3. **Reward-hacking** — model learns to never flag (high precision, zero recall) or always flag.
  *Mitigation:* balanced clean:error data + symmetric precision/recall reward shaping (SPEC).
- R4. **Optics / StemRIM** — "medical AI" title under your name. *Mitigation:* admin/billing framing
  only; trust-move note to Tamai first; research-artifact disclaimer; personal identity, fresh history.
- R5. **Prior-art creep** — RLVR space moves weekly. *Mitigation:* re-check arXiv before release;
  cite DRG-Sapphire (2505.21908) as the nearest open RL-for-billing-codes precedent.
