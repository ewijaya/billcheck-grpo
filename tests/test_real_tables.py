"""Slow test: load the real downloaded CMS tables and confirm the parsers work + the
engine runs end-to-end on a real-code bill. Skipped if data/cms/ isn't populated."""

from pathlib import Path

import pytest

from billcheck_reward import Bill, detect_violations, load_tables

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_CMS = REPO_ROOT / "data" / "cms"

_have_data = (DATA_CMS / "mue").exists() and any((DATA_CMS / "mue").glob("*.xlsx"))


@pytest.mark.slow
@pytest.mark.skipif(not _have_data, reason="data/cms/ not populated (run download_cms_tables.py)")
def test_real_tables_load_and_run():
    t = load_tables()
    # Sanity on scale — the real tables are large.
    assert len(t.mue_caps) > 1000, "MUE caps look too small"
    assert len(t.ptp_pairs) > 100_000, "PTP edits look too small"
    assert len(t.valid_codes) > 5000, "valid-code set looks too small"

    # MUE caps are positive integers.
    assert all(isinstance(v, int) and v >= 0 for v in list(t.mue_caps.values())[:1000])

    # PTP indicators are only 0/1/9.
    inds = set(list(t.ptp_pairs.values())[:5000])
    assert inds <= {0, 1, 9}, f"unexpected modifier indicators: {inds}"

    # End-to-end: a bill with a known valid HCPCS-II code runs without error.
    some_code = next(iter(t.valid_codes))
    bill = Bill.from_dicts([{"line_id": 1, "code": some_code, "units": 1}])
    flags = detect_violations(bill, t)  # should not raise
    assert isinstance(flags, list)


@pytest.mark.slow
@pytest.mark.skipif(not _have_data, reason="data/cms/ not populated")
def test_real_invalid_code_detected():
    t = load_tables()
    bogus = "ZZZZZ"
    assert not t.is_valid(bogus)
    bill = Bill.from_dicts([{"line_id": 1, "code": bogus, "units": 1}])
    flags = detect_violations(bill, t)
    assert any(f.type == "invalid_code" for f in flags)
