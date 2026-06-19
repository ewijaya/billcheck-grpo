"""Bill / flag data model + format validation for billcheck-grpo.

Everything here is code-NUMBERS-only (see docs/LICENSING.md): a line carries a CPT/HCPCS
code number, units, charge, date, optional modifier — never AMA descriptor text.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Iterable

# The four v1 error types (docs/PRD.md §5, DECISIONS.md D3) and their canonical rule tags.
ERROR_TYPES = ("unbundling", "mue_breach", "invalid_code", "duplicate")
RULE_FOR_TYPE = {
    "unbundling": "NCCI-PTP",
    "mue_breach": "MUE",
    "invalid_code": "CODE-VALIDITY",
    "duplicate": "DUPLICATE",
}

# CPT (5 digits) or HCPCS Level II / Category-III (letter + 4 alnum). Numbers only.
_CODE_RE = re.compile(r"^[0-9A-Z]{5}$")


@dataclass(frozen=True)
class LineItem:
    """One itemized bill line (UB-04 / CMS-1500 derived)."""

    line_id: int
    code: str
    units: int = 1
    charge: float = 0.0
    date_of_service: str = ""
    modifier: str | None = None

    def norm_code(self) -> str:
        return str(self.code).strip().upper()


@dataclass
class Bill:
    """An itemized bill = a list of line items."""

    lines: list[LineItem] = field(default_factory=list)

    @classmethod
    def from_dicts(cls, rows: Iterable[dict[str, Any]]) -> "Bill":
        items = []
        for i, r in enumerate(rows):
            items.append(
                LineItem(
                    line_id=int(r.get("line_id", i)),
                    code=str(r["code"]).strip().upper(),
                    units=int(r.get("units", 1)),
                    charge=float(r.get("charge", 0.0)),
                    date_of_service=str(r.get("date_of_service", "")),
                    modifier=(str(r["modifier"]).strip() or None) if r.get("modifier") else None,
                )
            )
        return cls(lines=items)

    def by_id(self) -> dict[int, LineItem]:
        return {ln.line_id: ln for ln in self.lines}


@dataclass(frozen=True)
class Flag:
    """A single flagged error. `lines` are line_ids; `detail` is rule-derived only (D9a)."""

    type: str
    lines: tuple[int, ...]
    rule: str = ""
    detail: str = ""

    def key(self) -> tuple[str, tuple[int, ...]]:
        """Identity for set comparison: (type, sorted line ids). Rule/detail excluded —
        rule correctness is scored separately as the citation bonus (SPEC §3)."""
        return (self.type, tuple(sorted(self.lines)))


def parse_flags(raw: Any) -> tuple[list[Flag], bool]:
    """Parse model output into Flags. Returns (flags, format_ok).

    Accepts either a JSON string or an already-parsed dict. `format_ok` is False on
    malformed JSON, missing/!list `flags`, or any flag with a bad type / non-int lines —
    this is the gate in SPEC §3 (malformed → reward floor).
    """
    obj: Any
    if isinstance(raw, str):
        try:
            obj = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            return [], False
    else:
        obj = raw

    if not isinstance(obj, dict) or "flags" not in obj or not isinstance(obj["flags"], list):
        return [], False

    flags: list[Flag] = []
    for f in obj["flags"]:
        if not isinstance(f, dict):
            return [], False
        ftype = f.get("type")
        lines = f.get("lines")
        if ftype not in ERROR_TYPES:
            return [], False
        if not isinstance(lines, list) or not lines or not all(isinstance(x, int) for x in lines):
            return [], False
        flags.append(
            Flag(
                type=ftype,
                lines=tuple(lines),
                rule=str(f.get("rule", "")),
                detail=str(f.get("detail", "")),
            )
        )
    return flags, True


def is_valid_code(code: str) -> bool:
    """Surface check: a code is well-formed (5-char alnum). Validity against the real
    HCPCS/CPT set is a table lookup (tables.py), this is only the shape gate."""
    return bool(_CODE_RE.match(str(code).strip().upper()))
