"""The verifiable reward (docs/SPEC.md §3).

    reward(B, F) = w_format · format_ok
                 + w_tp     · |true_positives|
                 - w_fp     · |false_positives|     (w_fp >= w_fn: false flags are worst)
                 - w_fn     · |false_negatives|
                 + w_rule   · rule_citation_correct

A true positive = a flag whose (type, lines) matches an actual engine violation. The rule
citation bonus is awarded per-TP when the flag names the correct rule tag. Malformed output
collapses to the format floor (gate). Everything is set comparison over the engine's output
— deterministic, no judge (DECISIONS.md D2).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from .engine import detect_violations
from .schema import RULE_FOR_TYPE, Bill, Flag, parse_flags
from .tables import RuleTables


@dataclass(frozen=True)
class RewardWeights:
    """Starting points from SPEC §3 / DECISIONS Q2 (tunable)."""

    w_format: float = 1.0
    w_tp: float = 1.0
    w_fp: float = 1.5   # >= w_fn by design
    w_fn: float = 1.0
    w_rule: float = 0.5
    format_floor: float = 0.0    # reward when output is malformed
    per_type_cap: int | None = None  # max TP credited per error type (anti-farming, SPEC §3)


@dataclass(frozen=True)
class RewardBreakdown:
    reward: float
    format_ok: bool
    true_positives: int
    false_positives: int
    false_negatives: int
    rule_citations_correct: int

    def as_dict(self) -> dict:
        return {
            "reward": self.reward,
            "format_ok": self.format_ok,
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "rule_citations_correct": self.rule_citations_correct,
        }


def _truth_flags(bill: Bill, tables: RuleTables | None, truth: list[Flag] | None) -> list[Flag]:
    if truth is not None:
        return truth
    if tables is None:
        raise ValueError("score() needs either `truth` flags or `tables` to derive them")
    return detect_violations(bill, tables)


def score(
    bill: Bill,
    flags,
    tables: RuleTables | None = None,
    truth: list[Flag] | None = None,
    weights: RewardWeights = RewardWeights(),
) -> RewardBreakdown:
    """Score model `flags` for `bill`.

    `flags` may be a JSON string, a dict, or a list[Flag]. Ground truth is taken from
    `truth` if given (the injected-error labels, SPEC §4) else computed from `tables`.
    Returns a RewardBreakdown (use `.reward` for the scalar).
    """
    # --- format gate ----------------------------------------------------
    if isinstance(flags, (str, dict)):
        model_flags, format_ok = parse_flags(flags)
    else:
        model_flags, format_ok = list(flags), True

    if not format_ok:
        return RewardBreakdown(
            reward=weights.format_floor,
            format_ok=False,
            true_positives=0,
            false_positives=0,
            false_negatives=0,
            rule_citations_correct=0,
        )

    truth_flags = _truth_flags(bill, tables, truth)

    truth_by_key = {f.key(): f for f in truth_flags}
    truth_keys = set(truth_by_key)

    # De-dupe identical model flags so spamming the same flag can't farm reward.
    model_by_key: dict = {}
    for f in model_flags:
        model_by_key.setdefault(f.key(), f)
    model_keys = set(model_by_key)

    tp_keys = model_keys & truth_keys
    fp_keys = model_keys - truth_keys
    fn_keys = truth_keys - model_keys

    # Per-type cap (anti-farming): credit at most N TP per error type.
    if weights.per_type_cap is not None:
        capped: set = set()
        counts: Counter = Counter()
        for k in tp_keys:
            ftype = k[0]
            if counts[ftype] < weights.per_type_cap:
                capped.add(k)
                counts[ftype] += 1
        tp_keys = capped

    # Rule-citation bonus: per TP, did the flag name the right rule tag?
    rule_ok = sum(
        1 for k in tp_keys if model_by_key[k].rule.upper() == RULE_FOR_TYPE[k[0]]
    )

    tp, fp, fn = len(tp_keys), len(fp_keys), len(fn_keys)
    reward = (
        weights.w_format * 1.0
        + weights.w_tp * tp
        - weights.w_fp * fp
        - weights.w_fn * fn
        + weights.w_rule * rule_ok
    )

    return RewardBreakdown(
        reward=reward,
        format_ok=True,
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        rule_citations_correct=rule_ok,
    )
