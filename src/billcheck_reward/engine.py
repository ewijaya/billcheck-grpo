"""The deterministic rules engine: given a bill, return the set of provable violations.

This is the ground-truth oracle (docs/SPEC.md §1): it both (a) verifies/labels bills at
data-gen time and (b) backs the reward at training time. Every check is a table lookup or
set comparison over code NUMBERS — no model, no judge (docs/LICENSING.md, DECISIONS.md D2).

The four v1 error types (DECISIONS.md D3), each provable by a public table:
  duplicate    : two lines with the same (code, modifier, date_of_service)
  invalid_code : code not in the valid HCPCS/CPT set
  mue_breach   : units on a line exceed that code's MUE cap
  unbundling   : two lines form an active NCCI PTP edit (modifier indicator 0 = no bypass)
"""

from __future__ import annotations

from collections import defaultdict

from .schema import RULE_FOR_TYPE, Bill, Flag
from .tables import RuleTables


def detect_violations(bill: Bill, tables: RuleTables) -> list[Flag]:
    """Return the canonical set of rule-confirmed violations on `bill`.

    Flags carry the rule tag and a structured, rule-derived `detail` (DECISIONS.md D9a) —
    never free-form advice. Line references are line_ids.
    """
    flags: list[Flag] = []

    # --- duplicate: same (code, modifier, date) on >1 line --------------
    groups: dict[tuple[str, str | None, str], list[int]] = defaultdict(list)
    for ln in bill.lines:
        groups[(ln.norm_code(), ln.modifier, ln.date_of_service)].append(ln.line_id)
    for (code, _mod, _dos), ids in groups.items():
        if len(ids) > 1:
            flags.append(
                Flag(
                    type="duplicate",
                    lines=tuple(sorted(ids)),
                    rule=RULE_FOR_TYPE["duplicate"],
                    detail=f"code {code} repeated on lines {sorted(ids)}",
                )
            )

    # --- invalid_code: not in the valid set -----------------------------
    for ln in bill.lines:
        if not tables.is_valid(ln.norm_code()):
            flags.append(
                Flag(
                    type="invalid_code",
                    lines=(ln.line_id,),
                    rule=RULE_FOR_TYPE["invalid_code"],
                    detail=f"code {ln.norm_code()} not in HCPCS/CPT valid set",
                )
            )

    # --- mue_breach: units over the per-code cap ------------------------
    for ln in bill.lines:
        cap = tables.mue_cap(ln.norm_code())
        if cap is not None and ln.units > cap:
            flags.append(
                Flag(
                    type="mue_breach",
                    lines=(ln.line_id,),
                    rule=RULE_FOR_TYPE["mue_breach"],
                    detail=f"units {ln.units} > cap {cap}",
                )
            )

    # --- unbundling: active PTP edit with no modifier bypass ------------
    # Indicator 0 = modifier can NEVER bypass -> always a violation if both billed.
    # Indicator 1 = a modifier may bypass -> violation only if neither line carries one.
    # Indicator 9 = not applicable -> not enforced as an error.
    lines = bill.lines
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            a, b = lines[i], lines[j]
            ind = tables.ptp_indicator(a.norm_code(), b.norm_code())
            if ind is None or ind == 9:
                continue
            if ind == 1 and (a.modifier or b.modifier):
                continue  # an allowed modifier present -> bypassed, not a violation
            ca, cb = a.norm_code(), b.norm_code()
            flags.append(
                Flag(
                    type="unbundling",
                    lines=tuple(sorted((a.line_id, b.line_id))),
                    rule=RULE_FOR_TYPE["unbundling"],
                    detail=f"{ca}/{cb} col1/col2 (modifier indicator {ind})",
                )
            )

    return flags
