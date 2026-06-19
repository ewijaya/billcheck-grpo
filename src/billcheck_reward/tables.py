"""Load the public CMS rule tables into fast in-memory lookups.

NUMBERS ONLY (docs/LICENSING.md): we read code numbers, the NCCI modifier indicator, the
MUE unit cap, and the HCPCS code set. We never read or store AMA CPT *descriptor text* —
the descriptor columns in the source files are ignored on purpose.

Three lookups:
  ptp_pairs : dict[(col1, col2)] -> modifier_indicator (0/1/9)   # active NCCI PTP edits
  mue_caps  : dict[code] -> int max units                        # MUE per-code cap
  valid_codes : set[str]                                         # HCPCS-II + any MUE/PTP code

The loaders match the real 2026Q3 file layout (verified against the downloaded tables):
  - MUE  .xlsx: AMA banner on row 0, header on row 1, then [code, MUE value, ...].
  - PTP  .xlsx: banner rows 0-1, header row 2, data from row 5+; cols [col1, col2, *, eff,
                deletion, modifier, rationale]; keep rows whose deletion date is '*' (active).
  - HCPCS .xlsx: header row 0 with a 'HCPC' column holding the 5-char code.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)  # bottleneck version notice

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_CMS = REPO_ROOT / "data" / "cms"

# Active-edit sentinel in the PTP deletion-date column.
_ACTIVE = {"*", "", "nan", "none"}


def _norm(code: object) -> str:
    return str(code).strip().upper()


@dataclass
class RuleTables:
    """The three deterministic lookups the engine queries."""

    ptp_pairs: dict[tuple[str, str], int] = field(default_factory=dict)
    mue_caps: dict[str, int] = field(default_factory=dict)
    valid_codes: set[str] = field(default_factory=set)

    # ---- queries -------------------------------------------------------
    def ptp_indicator(self, code_a: str, code_b: str) -> int | None:
        """Return the modifier indicator if (a, b) is an active PTP edit (in either
        column order), else None. Indicator 0 = no modifier bypass, 1 = bypass allowed,
        9 = not applicable."""
        a, b = _norm(code_a), _norm(code_b)
        if (a, b) in self.ptp_pairs:
            return self.ptp_pairs[(a, b)]
        if (b, a) in self.ptp_pairs:
            return self.ptp_pairs[(b, a)]
        return None

    def mue_cap(self, code: str) -> int | None:
        return self.mue_caps.get(_norm(code))

    def is_valid(self, code: str) -> bool:
        return _norm(code) in self.valid_codes


# ---------------------------------------------------------------------------
# Individual file parsers (numbers only)
# ---------------------------------------------------------------------------

def parse_mue_xlsx(path: Path) -> dict[str, int]:
    """code -> max units. Reads only the code + MUE-value columns (cols 0 and 1)."""
    df = pd.read_excel(path, header=1, usecols=[0, 1], dtype=str)
    caps: dict[str, int] = {}
    for code, val in zip(df.iloc[:, 0], df.iloc[:, 1]):
        if pd.isna(code) or pd.isna(val):
            continue
        c = _norm(code)
        try:
            caps[c] = int(float(str(val).strip()))
        except ValueError:
            continue
    return caps


def parse_ptp_xlsx(path: Path) -> dict[tuple[str, str], int]:
    """(col1, col2) -> modifier indicator, for ACTIVE edits only (deletion date '*').
    Reads cols [0]=col1, [1]=col2, [4]=deletion date, [5]=modifier indicator."""
    df = pd.read_excel(path, header=None, usecols=[0, 1, 4, 5], dtype=str)
    pairs: dict[tuple[str, str], int] = {}
    for col1, col2, deldate, modind in zip(
        df.iloc[:, 0], df.iloc[:, 1], df.iloc[:, 2], df.iloc[:, 3]
    ):
        if pd.isna(col1) or pd.isna(col2):
            continue
        a, b = _norm(col1), _norm(col2)
        # skip header/banner fragments: real codes are 5-char alnum
        if len(a) != 5 or len(b) != 5:
            continue
        if _norm(deldate) not in _ACTIVE:  # deleted edit — no longer enforced
            continue
        try:
            ind = int(float(str(modind).strip()[:1]))  # '1', '0', '9', or '9=not applicable'
        except (ValueError, IndexError):
            continue
        pairs[(a, b)] = ind
    return pairs


def parse_hcpcs_xlsx(path: Path) -> set[str]:
    """The valid HCPCS Level II code set — the 'HCPC' column only (no descriptors)."""
    df = pd.read_excel(path, dtype=str)
    col = "HCPC" if "HCPC" in df.columns else df.columns[0]
    return {_norm(c) for c in df[col].dropna() if _norm(c)}


# ---------------------------------------------------------------------------
# Top-level loader
# ---------------------------------------------------------------------------

def _glob_one(d: Path, pattern: str) -> list[Path]:
    return sorted(p for p in d.glob(pattern) if p.is_file())


def load_tables(data_cms: Path = DATA_CMS) -> RuleTables:
    """Build RuleTables from the downloaded CMS files under data/cms/.

    Aggregates all PTP parts (practitioner + hospital, f1..f4) and all MUE tables
    (practitioner / outpatient / DME). Valid-code set = HCPCS-II codes ∪ every code that
    appears in the MUE or PTP tables (so CPT numbers present in the edits count as valid).
    """
    data_cms = Path(data_cms)
    tables = RuleTables()

    # PTP — all .xlsx parts under ncci_ptp/
    for p in _glob_one(data_cms / "ncci_ptp", "*.xlsx"):
        tables.ptp_pairs.update(parse_ptp_xlsx(p))

    # MUE — all .xlsx tables under mue/
    for p in _glob_one(data_cms / "mue", "*.xlsx"):
        tables.mue_caps.update(parse_mue_xlsx(p))

    # HCPCS-II valid set
    for p in _glob_one(data_cms / "hcpcs2", "*ANWEB*.xlsx"):
        if "Transaction" in p.name or "Corrections" in p.name:
            continue
        tables.valid_codes |= parse_hcpcs_xlsx(p)

    # Any code appearing in MUE/PTP is, by construction, a real billable code.
    tables.valid_codes |= set(tables.mue_caps)
    for a, b in tables.ptp_pairs:
        tables.valid_codes.add(a)
        tables.valid_codes.add(b)

    return tables


_CACHE_PATH = DATA_CMS / ".cache" / "tables.pkl"


def load_tables_cached(data_cms: Path = DATA_CMS, rebuild: bool = False) -> RuleTables:
    """Same as load_tables() but caches the parsed lookups to a pickle.

    Parsing the real tables takes ~3min (1.7M PTP rows); the cache reloads in <1s.
    The cache lives under data/cms/.cache/ (git-ignored). Pass rebuild=True to refresh
    after re-downloading a new quarter. Numbers only — the pickle holds code numbers,
    indicators, and caps, never AMA descriptor text.
    """
    import pickle

    data_cms = Path(data_cms)
    cache = data_cms / ".cache" / "tables.pkl"
    if cache.exists() and not rebuild:
        with open(cache, "rb") as fh:
            d = pickle.load(fh)
        return RuleTables(
            ptp_pairs=d["ptp_pairs"], mue_caps=d["mue_caps"], valid_codes=d["valid_codes"]
        )
    tables = load_tables(data_cms)
    cache.parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "wb") as fh:
        pickle.dump(
            {
                "ptp_pairs": tables.ptp_pairs,
                "mue_caps": tables.mue_caps,
                "valid_codes": tables.valid_codes,
            },
            fh,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    return tables
