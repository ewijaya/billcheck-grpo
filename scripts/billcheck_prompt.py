"""Shared prompt rendering for billcheck-grpo (train / eval / SFT).

The student is trained, evaluated, and cold-started with the SAME system prompt and
the SAME bill rendering — any drift between them invalidates the base-vs-GRPO comparison,
so all three scripts import from here rather than redefining their own copies.

Numbers-only (docs/LICENSING.md): the bill rendering carries code numbers, units, charge,
date, optional modifier — never AMA descriptor text.
"""

from __future__ import annotations

import json

# The output contract (docs/SPEC.md §2): the model emits ONE JSON object {"flags": [...]}.
SYSTEM_PROMPT = (
    "You audit itemized medical bills for PROVABLE billing errors using public CMS rules. "
    "You are given a bill as JSON lines, each with line_id, code (CPT/HCPCS number), units, "
    "charge, date_of_service, and optional modifier.\n"
    "Flag ONLY errors a public rule can prove, of these four types:\n"
    '  "duplicate"    — same code+modifier+date on two lines\n'
    '  "invalid_code" — code is not a real HCPCS/CPT code\n'
    '  "mue_breach"   — units exceed the code\'s MUE cap\n'
    '  "unbundling"   — two codes form an NCCI PTP edit that may not be billed together\n'
    "Respond with ONE JSON object and nothing else:\n"
    '{"flags": [{"type": <one of the four>, "lines": [<line_id>, ...], "rule": <tag>}]}\n'
    "Use rule tags: NCCI-PTP, MUE, CODE-VALIDITY, DUPLICATE. "
    'A clean bill has no errors — respond with {"flags": []}.'
)


def render_bill(bill_rows: list[dict]) -> str:
    """Compact, numbers-only rendering of a bill (no AMA descriptor text)."""
    lines = []
    for r in bill_rows:
        d = {k: r[k] for k in ("line_id", "code", "units", "charge", "date_of_service") if k in r}
        if r.get("modifier"):
            d["modifier"] = r["modifier"]
        lines.append(json.dumps(d))
    return "BILL:\n" + "\n".join(lines)


def build_messages(bill_rows: list[dict]) -> list[dict]:
    """The chat messages a student sees for one bill (system + user)."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": render_bill(bill_rows)},
    ]


def target_completion(flags: list[dict]) -> str:
    """The gold assistant turn for SFT: the canonical {"flags": [...]} JSON.

    Emits type/lines/rule only (the fields the reward's set comparison + citation bonus
    use); `detail` is engine-derived and not required from the model (SPEC §2)."""
    compact = [{"type": f["type"], "lines": list(f["lines"]), "rule": f.get("rule", "")}
               for f in flags]
    return json.dumps({"flags": compact})


def extract_json(text: str) -> str:
    """Pull the first balanced {...} object out of a completion. The reward / parse_flags
    format gate handles the rest — a miss returns text as-is and scores the format floor."""
    start = text.find("{")
    if start == -1:
        return text
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return text[start:]
