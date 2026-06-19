"""Tests for the synthetic bill generator (scripts/generate_bills.py).

Uses the small in-memory `tables` fixture (conftest) so these run fast and don't need the
real CMS tables. Verifies free-label integrity: every generated label is exactly what the
engine detects, clean bills have no flags, and injection produces each error type.
"""

import importlib.util
import random
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

# Load scripts/generate_bills.py as a module (it's a script, not a package).
_spec = importlib.util.spec_from_file_location(
    "generate_bills", REPO_ROOT / "scripts" / "generate_bills.py"
)
genmod = importlib.util.module_from_spec(_spec)
sys.modules["generate_bills"] = genmod
_spec.loader.exec_module(genmod)

from billcheck_reward import Bill, detect_violations  # noqa: E402


@pytest.fixture
def pools(tables):
    rng = random.Random(0)
    # The fixture tables are tiny; give the pools what they need for each injection.
    p = genmod.CodePools(tables, rng)
    return p


def _engine_keys(bill, tables):
    return sorted((f.type, tuple(sorted(f.lines))) for f in detect_violations(bill, tables))


def test_clean_record_has_no_flags(pools, tables):
    rng = random.Random(1)
    rec = genmod.make_record(pools, rng, want_error=False, k=1)
    assert rec["label"] == "clean"
    assert rec["flags"] == []
    bill = Bill.from_dicts(rec["bill"])
    assert detect_violations(bill, tables) == []


@pytest.mark.parametrize("etype", list(genmod.ERROR_TYPES))
def test_each_injection_is_detected(pools, tables, etype):
    rng = random.Random(2)
    base = genmod.sample_clean_bill(pools, rng)
    injected = genmod.inject_error(base, pools, rng, etype)
    assert injected is not None
    types = {f.type for f in detect_violations(injected, tables)}
    assert etype in types


def test_error_record_label_matches_engine(pools, tables):
    rng = random.Random(3)
    for _ in range(20):
        rec = genmod.make_record(pools, rng, want_error=True, k=1)
        if rec is None:
            continue
        assert rec["label"] == "error"
        assert rec["flags"], "error record must carry >=1 flag"
        bill = Bill.from_dicts(rec["bill"])
        lbl = sorted((f["type"], tuple(sorted(f["lines"]))) for f in rec["flags"])
        assert lbl == _engine_keys(bill, tables)


def test_codes_are_numbers_only(pools):
    """No bill field carries prose / descriptor text — codes are 5-char, dates ISO."""
    rng = random.Random(4)
    recs = genmod.generate(pools, rng, n=40, clean_ratio=0.5, k_errors=1)
    for r in recs:
        for ln in r["bill"]:
            assert len(str(ln["code"])) == 5
            assert str(ln["date_of_service"]).startswith("2026-")


def test_clean_ratio_respected(pools):
    rng = random.Random(5)
    recs = genmod.generate(pools, rng, n=100, clean_ratio=0.5, k_errors=1)
    n_clean = sum(1 for r in recs if r["label"] == "clean")
    assert abs(n_clean / len(recs) - 0.5) <= 0.02
