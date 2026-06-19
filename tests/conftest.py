"""Test config: make `src/` importable and provide a small in-memory rule-table fixture.

The fixture lets the core logic tests run fast without parsing the 440k-row real CMS
tables. A separate `slow` test loads the real tables to confirm the parsers match the
actual 2026Q3 file layout.
"""

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from billcheck_reward import RuleTables  # noqa: E402


@pytest.fixture
def tables() -> RuleTables:
    """A tiny hand-built rule table with known, code-numbers-only content.

    valid codes: 11111, 22222, 33333, 44444, 55555, G0008
    MUE caps:    11111->2, 22222->1, G0008->1
    PTP edits:   (11111, 22222) indicator 0  -> never bypassable
                 (33333, 44444) indicator 1  -> modifier may bypass
                 (33333, 55555) indicator 9  -> not enforced
    (Codes are arbitrary numbers chosen for the test; no AMA descriptor text involved.)
    """
    return RuleTables(
        ptp_pairs={
            ("11111", "22222"): 0,
            ("33333", "44444"): 1,
            ("33333", "55555"): 9,
        },
        mue_caps={"11111": 2, "22222": 1, "G0008": 1},
        valid_codes={"11111", "22222", "33333", "44444", "55555", "G0008"},
    )
