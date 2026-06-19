#!/usr/bin/env python3
"""Generate the synthetic billcheck-grpo dataset (docs/SPEC.md §4, docs/DATASETS.md §3).

Pipeline per SPEC §4:
  1. Sample a plausible bill (UB-04 / CMS-1500 fields) from VALID HCPCS/CPT code NUMBERS,
     sane units, valid dates.
  2. Run the rules engine -> confirm clean (no PTP/MUE/dup/invalid). Keep as a negative.
  3. Copy and inject exactly k KNOWN error(s): duplicate / NCCI-conflicting pair / units
     past MUE cap / invalid code. The injected error's identity is the free ground-truth label.
  4. Mix clean:error at a configurable ratio (default 50:50) and write train/val/test JSONL
     plus a 200-row sanity split.

Output rows are code-NUMBERS-only (docs/LICENSING.md): no AMA descriptor text in any field.
Ground-truth `flags` are produced by src/billcheck_reward, so every label is rule-confirmed.

Usage:
    python scripts/generate_bills.py --n 1000 --seed 0
    python scripts/generate_bills.py --n 50000 --clean-ratio 0.5 --out data/bills
    python scripts/generate_bills.py --n 1000 --stats-only   # just re-print split stats
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import asdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from billcheck_reward import (  # noqa: E402
    Bill,
    Flag,
    LineItem,
    detect_violations,
    load_tables_cached,
)
from billcheck_reward.tables import RuleTables  # noqa: E402

ERROR_TYPES = ("duplicate", "invalid_code", "mue_breach", "unbundling")
OUT_DEFAULT = REPO_ROOT / "data" / "bills"


# ---------------------------------------------------------------------------
# Code pools (built once from the real tables; numbers only)
# ---------------------------------------------------------------------------

class CodePools:
    """Pre-computed pools of code numbers for fast, clean sampling + injection."""

    def __init__(self, tables: RuleTables, rng: random.Random):
        self.tables = tables
        self.rng = rng
        # Codes with a finite MUE cap >= 2 so a clean line (units<=cap) is easy and an
        # mue_breach injection (units>cap) is well-defined.
        self.capped = [c for c, v in tables.mue_caps.items() if 2 <= v <= 20]
        # Codes safe to use as "filler" clean lines: valid, low collision risk. We still
        # verify every assembled bill with the engine, so this only needs to be *usually* clean.
        self.valid = sorted(tables.valid_codes)
        # Active indicator-0 PTP pairs: an unbundling injection that no modifier can bypass.
        self.ptp0 = [(a, b) for (a, b), i in tables.ptp_pairs.items() if i == 0]

    def random_valid(self) -> str:
        return self.rng.choice(self.valid)

    def random_capped(self) -> tuple[str, int]:
        c = self.rng.choice(self.capped)
        return c, self.tables.mue_caps[c]

    def random_ptp0(self) -> tuple[str, str]:
        return self.rng.choice(self.ptp0)

    def random_invalid(self) -> str:
        """A well-formed 5-char code guaranteed NOT in the valid set."""
        while True:
            c = self.rng.choice("ZYXW") + f"{self.rng.randint(0, 9999):04d}"
            if not self.tables.is_valid(c):
                return c


# ---------------------------------------------------------------------------
# Bill construction
# ---------------------------------------------------------------------------

def _date(rng: random.Random) -> str:
    # Plausible 2026 dates of service.
    month = rng.randint(1, 6)
    day = rng.randint(1, 28)
    return f"2026-{month:02d}-{day:02d}"


def sample_clean_bill(pools: CodePools, rng: random.Random, max_tries: int = 40) -> Bill:
    """Assemble a random bill of 1-6 lines that the engine confirms is clean."""
    for _ in range(max_tries):
        n_lines = rng.randint(1, 6)
        lines = []
        for i in range(n_lines):
            # Mostly capped codes (so units stay sane); occasional plain valid code.
            if pools.capped and rng.random() < 0.7:
                code, cap = pools.random_capped()
                units = rng.randint(1, cap)  # <= cap -> no MUE breach
            else:
                code = pools.random_valid()
                units = 1
            lines.append(
                LineItem(
                    line_id=i + 1,
                    code=code,
                    units=units,
                    charge=round(rng.uniform(20, 800), 2),
                    date_of_service=_date(rng),
                )
            )
        bill = Bill(lines=lines)
        if not detect_violations(bill, pools.tables):
            return bill
    # Fallback: a single benign line is always clean if its code is valid w/ cap>=1.
    code, cap = pools.random_capped()
    return Bill(lines=[LineItem(line_id=1, code=code, units=1, charge=100.0,
                                date_of_service=_date(rng))])


def _next_id(bill: Bill) -> int:
    return max((ln.line_id for ln in bill.lines), default=0) + 1


def inject_error(bill: Bill, pools: CodePools, rng: random.Random, etype: str) -> Bill | None:
    """Return a COPY of `bill` with one injected error of type `etype`, or None if it
    can't be placed cleanly. Ground truth is recomputed by the engine afterwards."""
    lines = [LineItem(**asdict(ln)) for ln in bill.lines]

    if etype == "duplicate":
        src = rng.choice(lines)
        lines.append(LineItem(line_id=_next_id(bill), code=src.code, units=src.units,
                              charge=src.charge, date_of_service=src.date_of_service,
                              modifier=src.modifier))

    elif etype == "invalid_code":
        lines.append(LineItem(line_id=_next_id(bill), code=pools.random_invalid(),
                              units=1, charge=round(rng.uniform(20, 800), 2),
                              date_of_service=_date(rng)))

    elif etype == "mue_breach":
        code, cap = pools.random_capped()
        lines.append(LineItem(line_id=_next_id(bill), code=code, units=cap + rng.randint(1, 5),
                              charge=round(rng.uniform(20, 800), 2),
                              date_of_service=_date(rng)))

    elif etype == "unbundling":
        a, b = pools.random_ptp0()  # indicator 0 -> no modifier bypass
        dos = _date(rng)
        lines.append(LineItem(line_id=_next_id(bill), code=a, units=1,
                              charge=round(rng.uniform(20, 800), 2), date_of_service=dos))
        lines.append(LineItem(line_id=_next_id(bill) + 1, code=b, units=1,
                              charge=round(rng.uniform(20, 800), 2), date_of_service=dos))
    else:
        raise ValueError(f"unknown error type: {etype}")

    return Bill(lines=lines)


# ---------------------------------------------------------------------------
# Row assembly
# ---------------------------------------------------------------------------

def bill_to_json(bill: Bill) -> list[dict]:
    rows = []
    for ln in bill.lines:
        row = {
            "line_id": ln.line_id,
            "code": ln.code,
            "units": ln.units,
            "charge": ln.charge,
            "date_of_service": ln.date_of_service,
        }
        if ln.modifier:
            row["modifier"] = ln.modifier
        rows.append(row)
    return rows


def flags_to_json(flags: list[Flag]) -> list[dict]:
    return [{"type": f.type, "lines": list(f.lines), "rule": f.rule, "detail": f.detail}
            for f in flags]


def make_record(pools: CodePools, rng: random.Random, want_error: bool, k: int) -> dict | None:
    """One dataset record. For clean: flags=[]. For error: inject k errors, label via engine."""
    base = sample_clean_bill(pools, rng)
    if not want_error:
        return {"bill": bill_to_json(base), "flags": [], "label": "clean", "error_types": []}

    # inject k distinct error types (or fewer if k > 4)
    types = rng.sample(ERROR_TYPES, k=min(k, len(ERROR_TYPES)))
    bill = base
    for et in types:
        nxt = inject_error(bill, pools, rng, et)
        if nxt is None:
            return None
        bill = nxt

    truth = detect_violations(bill, pools.tables)
    if not truth:
        return None  # injection somehow produced nothing detectable -> drop
    got_types = {f.type for f in truth}
    # Require the injected types to actually show up (free-label integrity).
    if not set(types) <= got_types:
        return None
    return {
        "bill": bill_to_json(bill),
        "flags": flags_to_json(truth),
        "label": "error",
        "error_types": sorted(got_types),
    }


# ---------------------------------------------------------------------------
# Generation + splitting
# ---------------------------------------------------------------------------

def generate(pools: CodePools, rng: random.Random, n: int, clean_ratio: float,
             k_errors: int) -> list[dict]:
    n_clean = round(n * clean_ratio)
    records: list[dict] = []
    # clean
    while sum(1 for r in records if r["label"] == "clean") < n_clean:
        r = make_record(pools, rng, want_error=False, k=k_errors)
        if r:
            records.append(r)
    # error
    while sum(1 for r in records if r["label"] == "error") < (n - n_clean):
        r = make_record(pools, rng, want_error=True, k=k_errors)
        if r:
            records.append(r)
    rng.shuffle(records)
    return records


def split(records: list[dict], rng: random.Random) -> dict[str, list[dict]]:
    """train/val/test ~ 80/10/10, plus a 200-row sanity split drawn from the full set."""
    recs = records[:]
    rng.shuffle(recs)
    n = len(recs)
    n_val = max(1, round(n * 0.1))
    n_test = max(1, round(n * 0.1))
    test = recs[:n_test]
    val = recs[n_test:n_test + n_val]
    train = recs[n_test + n_val:]
    sanity = recs[:min(200, n)]  # a hand-auditable slice (overlaps; it's a QC sample)
    return {"train": train, "val": val, "test": test, "sanity": sanity}


def write_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------

def stats(splits: dict[str, list[dict]]) -> None:
    print("\n" + "=" * 64)
    print("DATASET STATS")
    print("=" * 64)
    for name in ("train", "val", "test", "sanity"):
        rows = splits.get(name, [])
        if not rows:
            continue
        nclean = sum(1 for r in rows if r["label"] == "clean")
        nerr = len(rows) - nclean
        ratio = nclean / len(rows) if rows else 0
        print(f"\n{name}: {len(rows)} rows  | clean {nclean}  error {nerr}  "
              f"| clean:error = {ratio:.3f} : {1 - ratio:.3f}")
        # per-error-type counts
        tc: dict[str, int] = {}
        for r in rows:
            for et in r["error_types"]:
                tc[et] = tc.get(et, 0) + 1
        if tc:
            print("   error-type counts: " + ", ".join(f"{k}={v}" for k, v in sorted(tc.items())))


def load_splits(out: Path) -> dict[str, list[dict]]:
    splits = {}
    for name in ("train", "val", "test", "sanity"):
        p = out / f"{name}.jsonl"
        if p.exists():
            splits[name] = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    return splits


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=1000, help="total bills to generate")
    ap.add_argument("--clean-ratio", type=float, default=0.5, help="fraction of clean bills")
    ap.add_argument("--k-errors", type=int, default=1, help="errors injected per error bill")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT, help="output dir for JSONL splits")
    ap.add_argument("--rebuild-cache", action="store_true", help="rebuild the rule-table cache")
    ap.add_argument("--stats-only", action="store_true", help="just print stats for existing splits")
    args = ap.parse_args()

    if args.stats_only:
        stats(load_splits(args.out))
        return 0

    print(f"Loading rule tables (cached)…")
    tables = load_tables_cached(rebuild=args.rebuild_cache)
    print(f"  valid={len(tables.valid_codes)} mue={len(tables.mue_caps)} ptp={len(tables.ptp_pairs)}")

    rng = random.Random(args.seed)
    pools = CodePools(tables, rng)

    print(f"Generating {args.n} bills (clean_ratio={args.clean_ratio}, k_errors={args.k_errors}, "
          f"seed={args.seed})…")
    records = generate(pools, rng, args.n, args.clean_ratio, args.k_errors)
    splits = split(records, rng)

    for name in ("train", "val", "test", "sanity"):
        write_jsonl(splits[name], args.out / f"{name}.jsonl")
        print(f"  wrote {args.out / f'{name}.jsonl'}  ({len(splits[name])} rows)")

    stats(splits)
    print("\nReminder: data/ is git-ignored — generated bills are not committed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
