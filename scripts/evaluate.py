#!/usr/bin/env python3
"""Evaluate a student on the held-out bills: precision / recall / F1 vs the rules engine.

This is the measuring stick that GATES Phase 3 (docs/ROADMAP.md: "GRPO model > base model
on held-out F1") and produces the Phase-4 headline numbers (docs/SPEC.md §7). It scores the
model's flags against the dataset's engine-derived ground truth using the SAME Flag.key()
set comparison the reward uses — so eval and reward agree by construction.

Metrics (SPEC §7):
  precision / recall / F1   overall and per error type (flag-level, keyed on (type, lines))
  hallucination rate        false flags per CLEAN bill (the trust-breaker, SPEC §3)
  rule-citation accuracy    of the true-positive flags, fraction naming the right rule tag
  format rate               fraction of completions that are valid JSON (the gate)

Usage:
    source ~/.secrets
    # frozen base model (zero-shot baseline):
    python scripts/evaluate.py --model e4b --split test
    # base + a trained LoRA adapter (the GRPO student):
    python scripts/evaluate.py --model e4b --adapter out/billcheck-grpo/checkpoint-25 --split test
    # compare both in one call (prints a base-vs-adapter table):
    python scripts/evaluate.py --model e4b --adapter out/billcheck-grpo/checkpoint-25 --compare

Deterministic (greedy, temperature 0) so anyone re-running gets the same numbers (SPEC §7).
"""

from __future__ import annotations

import unsloth  # noqa: F401  (isort: skip — must precede transformers/trl)
from unsloth import FastModel

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import _compat  # noqa: E402,F401  (peft/transformers tensor_parallel shim; import early)
from billcheck_reward import RULE_FOR_TYPE, parse_flags  # noqa: E402
from billcheck_prompt import build_messages, extract_json  # noqa: E402

MODELS = {
    "e2b": "unsloth/gemma-3-1b-it",
    "e4b": "unsloth/gemma-3-4b-it",
}
DATA_DIR = REPO_ROOT / "data" / "bills"


@dataclass
class Metrics:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    rule_ok: int = 0          # of TP, named the right rule tag
    clean_bills: int = 0
    clean_false_flags: int = 0  # any flags emitted on a clean bill
    format_ok: int = 0
    n: int = 0

    def precision(self) -> float:
        d = self.tp + self.fp
        return self.tp / d if d else 0.0

    def recall(self) -> float:
        d = self.tp + self.fn
        return self.tp / d if d else 0.0

    def f1(self) -> float:
        p, r = self.precision(), self.recall()
        return 2 * p * r / (p + r) if (p + r) else 0.0

    def hallucination_rate(self) -> float:
        """False flags per clean bill — the trust-breaker (SPEC §3)."""
        return self.clean_false_flags / self.clean_bills if self.clean_bills else 0.0

    def citation_acc(self) -> float:
        return self.rule_ok / self.tp if self.tp else 0.0

    def format_rate(self) -> float:
        return self.format_ok / self.n if self.n else 0.0


def load_rows(split: str) -> list[dict]:
    path = DATA_DIR / f"{split}.jsonl"
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def truth_keys(flags: list[dict]) -> set:
    return {(f["type"], tuple(sorted(f["lines"]))) for f in flags}


def make_lora_request(adapter: str | None):
    """Build a vLLM LoRARequest for the adapter, or None for the frozen base.

    With fast_inference (vLLM), a LoRA is applied per-generation via lora_request — NOT via
    HF's model.load_adapter (which breaks on the peft/transformers tensor-parallel import in
    this stack). The same vLLM LoRA path GRPO trains through."""
    if not adapter:
        return None
    from vllm.lora.request import LoRARequest

    return LoRARequest("billcheck", 1, str(Path(adapter).resolve()))


def generate(model, tokenizer, rows: list[dict], max_new_tokens: int, lora_request=None) -> list[str]:
    """Greedy (deterministic) batched generation via Unsloth's vLLM fast path.

    `lora_request` (a vLLM LoRARequest) applies a trained adapter on top of the frozen base;
    None evaluates the base model itself."""
    from vllm import SamplingParams

    prompts = [
        tokenizer.apply_chat_template(build_messages(r["bill"]), tokenize=False,
                                      add_generation_prompt=True)
        for r in rows
    ]
    sp = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
    # Unsloth attaches fast_generate when fast_inference=True.
    outs = model.fast_generate(prompts, sampling_params=sp, lora_request=lora_request)
    return [o.outputs[0].text for o in outs]


def evaluate(completions: list[str], rows: list[dict]) -> tuple[Metrics, dict[str, Metrics]]:
    overall = Metrics()
    per_type: dict[str, Metrics] = {t: Metrics() for t in RULE_FOR_TYPE}

    for comp, rec in zip(completions, rows):
        overall.n += 1
        model_flags, ok = parse_flags(extract_json(comp))
        if ok:
            overall.format_ok += 1
        # malformed output flags nothing (the format gate): no TP, truth all become FN.

        truth = truth_keys(rec["flags"])
        truth_rule = {(f["type"], tuple(sorted(f["lines"]))): f.get("rule", "") for f in rec["flags"]}
        model_by_key = {}
        for f in (model_flags if ok else []):
            model_by_key.setdefault(f.key(), f)
        pred = set(model_by_key)

        tp_keys = pred & truth
        fp_keys = pred - truth
        fn_keys = truth - pred

        overall.tp += len(tp_keys)
        overall.fp += len(fp_keys)
        overall.fn += len(fn_keys)
        for k in tp_keys:
            if model_by_key[k].rule.upper() == RULE_FOR_TYPE[k[0]]:
                overall.rule_ok += 1

        # per-type (keyed on the flag type)
        for k in tp_keys:
            per_type[k[0]].tp += 1
        for k in fp_keys:
            per_type[k[0]].fp += 1
        for k in fn_keys:
            per_type[k[0]].fn += 1

        # hallucination: flags emitted on a CLEAN bill
        if rec["label"] == "clean":
            overall.clean_bills += 1
            if pred:
                overall.clean_false_flags += len(pred)

    return overall, per_type


def print_report(name: str, overall: Metrics, per_type: dict[str, Metrics]) -> None:
    print(f"\n{'='*66}\n  {name}\n{'='*66}")
    print(f"  bills            : {overall.n}  (clean {overall.clean_bills})")
    print(f"  format rate      : {overall.format_rate():.3f}")
    print(f"  precision        : {overall.precision():.3f}")
    print(f"  recall           : {overall.recall():.3f}")
    print(f"  F1               : {overall.f1():.3f}")
    print(f"  hallucination/bill: {overall.hallucination_rate():.3f}  "
          f"(false flags on clean bills)")
    print(f"  rule-citation acc: {overall.citation_acc():.3f}")
    print(f"  TP/FP/FN         : {overall.tp} / {overall.fp} / {overall.fn}")
    print("  per error type   :")
    for t, m in per_type.items():
        if m.tp + m.fp + m.fn == 0:
            continue
        print(f"    {t:<13}: P={m.precision():.3f} R={m.recall():.3f} F1={m.f1():.3f}  "
              f"(TP {m.tp} FP {m.fp} FN {m.fn})")


def load_model(model_tag: str, max_seq_len: int, lora_rank: int):
    """Load the frozen base with vLLM fast inference. Adapters are applied per-generation
    via a LoRARequest (see make_lora_request), so the base is loaded once and reused for
    both the base and adapter passes."""
    model, tokenizer = FastModel.from_pretrained(
        model_name=model_tag,
        max_seq_length=max_seq_len,
        load_in_4bit=True,
        fast_inference=True,
        max_lora_rank=lora_rank,
        gpu_memory_utilization=0.6,
    )
    return model, tokenizer


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", choices=list(MODELS), default="e4b")
    ap.add_argument("--base-path", type=str, default=None,
                    help="override the base model with a path (e.g. the SFT-merged base "
                         "out/billcheck-sft-merged). With --compare, the base pass IS the "
                         "SFT model and the adapter pass is SFT+GRPO.")
    ap.add_argument("--base-label", type=str, default=None,
                    help="label for the base pass in the report (e.g. 'SFT')")
    ap.add_argument("--adapter-label", type=str, default=None,
                    help="label for the adapter pass (e.g. 'SFT+GRPO')")
    ap.add_argument("--adapter", type=str, default=None,
                    help="path to a trained LoRA adapter dir (the GRPO/SFT student)")
    ap.add_argument("--compare", action="store_true",
                    help="evaluate BOTH base and base+adapter, print a comparison")
    ap.add_argument("--split", choices=["test", "val", "sanity", "train"], default="test")
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--lora-rank", type=int, default=16)
    args = ap.parse_args()

    rows = load_rows(args.split)
    nclean = sum(1 for r in rows if r["label"] == "clean")
    print(f"Split '{args.split}': {len(rows)} bills ({nclean} clean, {len(rows)-nclean} error)")

    model_tag = args.base_path or MODELS[args.model]
    base_name = args.base_label or ("BASE (frozen, zero-shot)" if not args.base_path
                                    else f"BASE ({model_tag})")
    adapter_name = args.adapter_label or f"+adapter ({args.adapter})"
    results: dict[str, tuple[Metrics, dict]] = {}

    if args.compare:
        if not args.adapter:
            ap.error("--compare requires --adapter")
        model, tokenizer = load_model(model_tag, args.max_seq_len, args.lora_rank)
        # Base pass — evaluate AND print immediately so a later failure can't lose it.
        comps = generate(model, tokenizer, rows, args.max_new_tokens, lora_request=None)
        results[base_name] = evaluate(comps, rows)
        print_report(base_name, *results[base_name])
        # Adapter pass — same base model, LoRA applied via vLLM lora_request.
        lreq = make_lora_request(args.adapter)
        comps = generate(model, tokenizer, rows, args.max_new_tokens, lora_request=lreq)
        results[adapter_name] = evaluate(comps, rows)
        print_report(adapter_name, *results[adapter_name])
    else:
        label = f"{args.model} + {args.adapter}" if args.adapter else f"{args.model} (frozen base)"
        model, tokenizer = load_model(model_tag, args.max_seq_len, args.lora_rank)
        lreq = make_lora_request(args.adapter)
        comps = generate(model, tokenizer, rows, args.max_new_tokens, lora_request=lreq)
        results[label] = evaluate(comps, rows)
        print_report(label, *results[label])

    # Gate verdict when comparing: adapter pass vs base pass.
    if args.compare:
        names = list(results)
        base_f1 = results[names[0]][0].f1()
        grpo_f1 = results[names[1]][0].f1()
        print(f"\n{'='*66}")
        print(f"  GATE: {names[1]} F1 {grpo_f1:.3f}  vs  {names[0]} F1 {base_f1:.3f}  "
              f"-> {'PASS ✓' if grpo_f1 > base_f1 else ('TIE/FAIL — not > base' )}")
        print(f"{'='*66}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
