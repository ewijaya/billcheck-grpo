"""billcheck_reward — deterministic NCCI/MUE/validity rules-engine reward.

Public API (see docs/SPEC.md §3, docs/LICENSING.md):
    Bill, LineItem, Flag        — code-NUMBERS-only data model
    RuleTables, load_tables     — CMS NCCI PTP / MUE / HCPCS-II lookups
    detect_violations           — ground-truth oracle (labels + reward backbone)
    score, RewardWeights        — the verifiable reward function

Uses CPT/HCPCS code NUMBERS only — never AMA descriptor text.
"""

from .engine import detect_violations
from .reward import RewardBreakdown, RewardWeights, score
from .schema import (
    ERROR_TYPES,
    RULE_FOR_TYPE,
    Bill,
    Flag,
    LineItem,
    is_valid_code,
    parse_flags,
)
from .tables import RuleTables, load_tables, load_tables_cached

__all__ = [
    "Bill",
    "LineItem",
    "Flag",
    "ERROR_TYPES",
    "RULE_FOR_TYPE",
    "parse_flags",
    "is_valid_code",
    "RuleTables",
    "load_tables",
    "load_tables_cached",
    "detect_violations",
    "score",
    "RewardWeights",
    "RewardBreakdown",
]
