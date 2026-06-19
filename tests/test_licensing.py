"""Licensing guard (docs/LICENSING.md): the engine output and data model must carry
code NUMBERS only — no AMA CPT descriptor text. `detail` stays structured (DECISIONS D9a)."""

import json

from billcheck_reward import Bill, Flag, detect_violations, parse_flags


def test_flag_detail_is_structured_not_prose(tables):
    bill = Bill.from_dicts([
        {"line_id": 1, "code": "11111", "units": 9, "date_of_service": "2026-01-02"},
    ])
    flags = detect_violations(bill, tables)
    detail = flags[0].detail.lower()
    # Rule-derived detail: codes / units / caps only. No advisory verbs (D9a guard).
    for forbidden in ("resubmit", "should", "recommend", "modifier 59 to", "rebill", "advice"):
        assert forbidden not in detail


def test_no_descriptor_field_in_schema():
    # The Flag/LineItem models have no field that could hold AMA descriptor text.
    assert "descriptor" not in Flag.__dataclass_fields__
    from billcheck_reward import LineItem
    assert "descriptor" not in LineItem.__dataclass_fields__
    assert "description" not in LineItem.__dataclass_fields__


def test_parse_flags_round_trips_numbers_only():
    raw = {"flags": [{"type": "duplicate", "lines": [2, 5], "rule": "DUPLICATE"}]}
    flags, ok = parse_flags(json.dumps(raw))
    assert ok
    assert flags[0].type == "duplicate" and flags[0].lines == (2, 5)
