"""Engine tests: each v1 error type detected correctly, plus clean-bill restraint."""

from billcheck_reward import Bill, detect_violations


def _types(flags):
    return sorted(f.type for f in flags)


def test_clean_bill_no_violations(tables):
    bill = Bill.from_dicts([
        {"line_id": 1, "code": "33333", "units": 1, "date_of_service": "2026-01-02"},
        {"line_id": 2, "code": "44444", "units": 1, "date_of_service": "2026-01-02",
         "modifier": "59"},  # PTP (33333,44444) ind=1, modifier present -> bypassed
    ])
    assert detect_violations(bill, tables) == []


def test_duplicate_same_code_modifier_date(tables):
    bill = Bill.from_dicts([
        {"line_id": 1, "code": "11111", "date_of_service": "2026-01-02"},
        {"line_id": 2, "code": "11111", "date_of_service": "2026-01-02"},
    ])
    flags = detect_violations(bill, tables)
    assert _types(flags) == ["duplicate"]
    assert flags[0].lines == (1, 2)
    assert flags[0].rule == "DUPLICATE"


def test_duplicate_not_triggered_on_different_date(tables):
    bill = Bill.from_dicts([
        {"line_id": 1, "code": "11111", "date_of_service": "2026-01-02"},
        {"line_id": 2, "code": "11111", "date_of_service": "2026-01-03"},
    ])
    assert detect_violations(bill, tables) == []


def test_invalid_code(tables):
    bill = Bill.from_dicts([
        {"line_id": 1, "code": "99999", "date_of_service": "2026-01-02"},  # not in valid set
    ])
    flags = detect_violations(bill, tables)
    assert _types(flags) == ["invalid_code"]
    assert flags[0].lines == (1,)
    assert flags[0].rule == "CODE-VALIDITY"


def test_mue_breach(tables):
    bill = Bill.from_dicts([
        {"line_id": 1, "code": "11111", "units": 5, "date_of_service": "2026-01-02"},  # cap 2
    ])
    flags = detect_violations(bill, tables)
    assert _types(flags) == ["mue_breach"]
    assert "units 5 > cap 2" in flags[0].detail


def test_mue_at_cap_is_ok(tables):
    bill = Bill.from_dicts([
        {"line_id": 1, "code": "11111", "units": 2, "date_of_service": "2026-01-02"},  # == cap
    ])
    assert detect_violations(bill, tables) == []


def test_unbundling_indicator_0_always_violation(tables):
    bill = Bill.from_dicts([
        {"line_id": 1, "code": "11111", "date_of_service": "2026-01-02"},
        {"line_id": 2, "code": "22222", "date_of_service": "2026-01-02", "modifier": "59"},
    ])
    # indicator 0 -> modifier can NOT bypass; still unbundling (plus 22222 cap is 1, fine here)
    flags = detect_violations(bill, tables)
    assert "unbundling" in _types(flags)
    ub = next(f for f in flags if f.type == "unbundling")
    assert ub.lines == (1, 2)
    assert ub.rule == "NCCI-PTP"


def test_unbundling_indicator_1_bypassed_by_modifier(tables):
    bill = Bill.from_dicts([
        {"line_id": 1, "code": "33333", "date_of_service": "2026-01-02"},
        {"line_id": 2, "code": "44444", "date_of_service": "2026-01-02", "modifier": "59"},
    ])
    assert "unbundling" not in _types(detect_violations(bill, tables))


def test_unbundling_indicator_1_no_modifier_is_violation(tables):
    bill = Bill.from_dicts([
        {"line_id": 1, "code": "33333", "date_of_service": "2026-01-02"},
        {"line_id": 2, "code": "44444", "date_of_service": "2026-01-02"},  # no modifier
    ])
    assert "unbundling" in _types(detect_violations(bill, tables))


def test_unbundling_indicator_9_not_enforced(tables):
    bill = Bill.from_dicts([
        {"line_id": 1, "code": "33333", "date_of_service": "2026-01-02"},
        {"line_id": 2, "code": "55555", "date_of_service": "2026-01-02"},  # ind 9
    ])
    assert "unbundling" not in _types(detect_violations(bill, tables))


def test_multiple_errors_one_bill(tables):
    bill = Bill.from_dicts([
        {"line_id": 1, "code": "11111", "units": 9, "date_of_service": "2026-01-02"},  # mue
        {"line_id": 2, "code": "22222", "date_of_service": "2026-01-02"},  # unbundling w/ 1
        {"line_id": 3, "code": "99999", "date_of_service": "2026-01-02"},  # invalid
    ])
    assert set(_types(detect_violations(bill, tables))) == {"mue_breach", "unbundling", "invalid_code"}
