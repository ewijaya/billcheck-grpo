"""Pure-Python scoring for billcheck (no GPU/unsloth deps).

Shared by scripts/evaluate.py (local GRPO student) and scripts/baseline_claude.py (Claude
via the CLI), so every model is scored by the SAME metrics against the SAME engine-derived
ground truth — keying flags on (type, sorted line_ids) exactly as the reward does.

Metrics (docs/SPEC.md §7): precision/recall/F1 overall + per error type, hallucination rate
(false flags per clean bill), rule-citation accuracy, format rate.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from billcheck_reward import RULE_FOR_TYPE, parse_flags  # noqa: E402
from billcheck_prompt import extract_json  # noqa: E402

DATA_DIR = REPO_ROOT / "data" / "bills"


@dataclass
class Metrics:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    rule_ok: int = 0            # of TP, named the right rule tag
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


def evaluate(completions: list[str], rows: list[dict]) -> tuple[Metrics, dict[str, Metrics]]:
    """Score raw model completions (any source) against engine ground truth."""
    overall = Metrics()
    per_type: dict[str, Metrics] = {t: Metrics() for t in RULE_FOR_TYPE}

    for comp, rec in zip(completions, rows):
        overall.n += 1
        model_flags, ok = parse_flags(extract_json(comp))
        if ok:
            overall.format_ok += 1
        # malformed output flags nothing (the format gate): no TP, truth all become FN.

        truth = truth_keys(rec["flags"])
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

        for k in tp_keys:
            per_type[k[0]].tp += 1
        for k in fp_keys:
            per_type[k[0]].fp += 1
        for k in fn_keys:
            per_type[k[0]].fn += 1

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
