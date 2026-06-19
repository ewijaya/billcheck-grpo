#!/usr/bin/env python3
"""Download the current-quarter CMS rule tables for the billcheck-grpo reward engine.

Fetches three public CMS sources into data/cms/ (git-ignored):

  data/cms/ncci_ptp/   NCCI Procedure-to-Procedure edits (Practitioner + Hospital Outpatient)
  data/cms/mue/        Medically Unlikely Edits (Practitioner / Outpatient Hospital / DME)
  data/cms/hcpcs2/     HCPCS Level II alpha-numeric code set (numbers + FREE descriptors)

CMS re-posts these every quarter (effective Jan 1 / Apr 1 / Jul 1 / Oct 1) with a new
version tag in the filename (e.g. 2026q3, v322r0, july-2026), so the exact URLs are NOT
date-derivable. This script SCRAPES each landing page, finds the latest-quarter file links,
and downloads those — it never hard-codes a stale URL. See docs/DATASETS.md.

Licensing (docs/LICENSING.md): the NCCI PTP files are served from behind CMS's AMA
click-through license because CPT code *numbers* are AMA-maintained. Downloading them
LOCALLY into the git-ignored data/ dir is the intended workflow; the hard rule is that
no AMA CPT *descriptor text* is ever committed or redistributed. The reward engine reads
code NUMBERS only. MUE and HCPCS-II are CMS-public and free.

Usage:
    python scripts/download_cms_tables.py            # download everything, skip existing
    python scripts/download_cms_tables.py --force    # re-download even if present
    python scripts/download_cms_tables.py --quarter 2026q3   # pin a quarter (default: latest)
"""

from __future__ import annotations

import argparse
import re
import sys
import zipfile
from pathlib import Path
from urllib.parse import urljoin

import requests

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_CMS = REPO_ROOT / "data" / "cms"

CMS_BASE = "https://www.cms.gov"
UA = "Mozilla/5.0 (billcheck-grpo CMS table downloader; research artifact)"

PTP_PAGE = (
    f"{CMS_BASE}/medicare/coding-billing/national-correct-coding-initiative-ncci-edits/"
    "medicare-ncci-procedure-procedure-ptp-edits"
)
MUE_PAGE = (
    f"{CMS_BASE}/medicare/coding-billing/national-correct-coding-initiative-ncci-edits/"
    "medicare-ncci-medically-unlikely-edits-mues"
)
HCPCS_PAGE = (
    f"{CMS_BASE}/medicare/coding-billing/healthcare-common-procedure-system/quarterly-update"
)

# CMS landing pages link the PTP zips through an AMA-license interstitial
# (/license/ama?file=/files/zip/...). The /files/zip/<name> path serves the actual zip,
# so we extract the embedded file path and download that directly.
LICENSE_PREFIX_RE = re.compile(r"^/license/ama\?file=")

QUARTER_RE = re.compile(r"(20\d{2})[\s\-_]*q[\s\-_]*([1-4])", re.IGNORECASE)  # 2026q3 / 2026-q3
MONTH_TO_Q = {
    "january": 1, "april": 2, "july": 3, "october": 4,
}
Q_TO_MONTH = {v: k for k, v in MONTH_TO_Q.items()}


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": UA})
    return s


def _get_html(sess: requests.Session, url: str) -> str:
    r = sess.get(url, timeout=60)
    r.raise_for_status()
    return r.text


def _hrefs(html: str) -> list[str]:
    """All href values on the page, with the AMA-license interstitial stripped to the
    direct /files/zip/ path and &amp; un-escaped."""
    out = []
    for raw in re.findall(r'href="([^"]+)"', html):
        h = raw.replace("&amp;", "&")
        if LICENSE_PREFIX_RE.match(h):
            h = LICENSE_PREFIX_RE.sub("", h)  # -> /files/zip/<name>.zip
        h = h.replace("/files/zip//", "/files/zip/")  # CMS occasionally double-slashes
        out.append(h)
    return out


def _zip_links(html: str) -> list[str]:
    return sorted({h for h in _hrefs(html) if h.lower().endswith(".zip")})


# ---------------------------------------------------------------------------
# Quarter selection
# ---------------------------------------------------------------------------

def _quarter_key_from_qtag(link: str) -> tuple[int, int] | None:
    """Extract (year, quarter) from a '2026q3'-style filename, else None."""
    m = QUARTER_RE.search(link)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def _quarter_key_from_month(link: str) -> tuple[int, int] | None:
    """Extract (year, quarter) from a 'july-2026'-style HCPCS filename, else None."""
    m = re.search(r"(january|april|july|october)-(20\d{2})", link, re.IGNORECASE)
    if not m:
        return None
    return int(m.group(2)), MONTH_TO_Q[m.group(1).lower()]


def _latest_quarter(keys: list[tuple[int, int]]) -> tuple[int, int]:
    return max(keys)


def _pin(quarter: str | None) -> tuple[int, int] | None:
    if not quarter:
        return None
    m = QUARTER_RE.search(quarter)
    if not m:
        raise SystemExit(f"--quarter must look like 2026q3, got: {quarter!r}")
    return int(m.group(1)), int(m.group(2))


# ---------------------------------------------------------------------------
# Source resolvers — each returns the list of zip URLs to download for that source
# ---------------------------------------------------------------------------

def resolve_ptp(sess: requests.Session, want: tuple[int, int] | None) -> tuple[tuple[int, int], list[str]]:
    """NCCI PTP: practitioner (ccipra) + hospital outpatient (ccioph), parts f1..f4 each."""
    links = _zip_links(_get_html(sess, PTP_PAGE))
    edit_links = [
        h for h in links
        if re.search(r"ptp-edits", h, re.IGNORECASE)
        and re.search(r"(ccipra|ccioph)", h, re.IGNORECASE)
        and _quarter_key_from_qtag(h)
    ]
    if not edit_links:
        raise SystemExit("PTP: no ptp-edits zip links found on the landing page (page layout changed?)")
    quarters = {_quarter_key_from_qtag(h) for h in edit_links}
    q = want if want in quarters else _latest_quarter(list(quarters))
    chosen = [urljoin(CMS_BASE, h) for h in edit_links if _quarter_key_from_qtag(h) == q]
    return q, sorted(set(chosen))


def resolve_mue(sess: requests.Session, want: tuple[int, int] | None) -> tuple[tuple[int, int], list[str]]:
    """MUE: practitioner + facility-outpatient-hospital + dme-supplier full tables."""
    links = _zip_links(_get_html(sess, MUE_PAGE))
    table_links = [
        h for h in links
        if re.search(r"mue-table", h, re.IGNORECASE)
        and re.search(r"(practitioner|outpatient-hospital|dme-supplier)", h, re.IGNORECASE)
        and _quarter_key_from_qtag(h)
    ]
    if not table_links:
        raise SystemExit("MUE: no mue-table zip links found on the landing page (page layout changed?)")
    quarters = {_quarter_key_from_qtag(h) for h in table_links}
    q = want if want in quarters else _latest_quarter(list(quarters))
    chosen = [urljoin(CMS_BASE, h) for h in table_links if _quarter_key_from_qtag(h) == q]
    return q, sorted(set(chosen))


def resolve_hcpcs(sess: requests.Session, want: tuple[int, int] | None) -> tuple[tuple[int, int], list[str]]:
    """HCPCS Level II: the single alpha-numeric file for the quarter."""
    links = _zip_links(_get_html(sess, HCPCS_PAGE))
    code_links = [
        h for h in links
        if re.search(r"alpha-numeric-hcpcs", h, re.IGNORECASE)
        and _quarter_key_from_month(h)
    ]
    if not code_links:
        raise SystemExit("HCPCS: no alpha-numeric-hcpcs zip links found (page layout changed?)")
    quarters = {_quarter_key_from_month(h) for h in code_links}
    q = want if want in quarters else _latest_quarter(list(quarters))
    chosen = [urljoin(CMS_BASE, h) for h in code_links if _quarter_key_from_month(h) == q]
    return q, sorted(set(chosen))


# ---------------------------------------------------------------------------
# Download + unzip
# ---------------------------------------------------------------------------

def download(sess: requests.Session, url: str, dest_dir: Path, force: bool) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    fname = url.rstrip("/").split("/")[-1]
    out = dest_dir / fname
    if out.exists() and out.stat().st_size > 0 and not force:
        print(f"    skip (cached): {fname}  [{out.stat().st_size:,} bytes]")
        return out
    print(f"    GET {url}")
    with sess.get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        ctype = r.headers.get("content-type", "")
        if "html" in ctype.lower():
            raise SystemExit(
                f"    expected a zip but got HTML for {url} "
                f"(content-type={ctype!r}) — license gate not bypassed?"
            )
        tmp = out.with_suffix(out.suffix + ".part")
        n = 0
        with open(tmp, "wb") as fh:
            for chunk in r.iter_content(chunk_size=1 << 16):
                fh.write(chunk)
                n += len(chunk)
        tmp.replace(out)
    print(f"    saved {fname}  [{n:,} bytes]")
    return out


def unzip(zip_path: Path, dest_dir: Path) -> list[Path]:
    if not zipfile.is_zipfile(zip_path):
        raise SystemExit(f"    not a valid zip: {zip_path}")
    extracted = []
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            target = dest_dir / Path(info.filename).name  # flatten any nesting
            with zf.open(info) as src, open(target, "wb") as dst:
                dst.write(src.read())
            extracted.append(target)
    print(f"    unzipped {len(extracted)} file(s) from {zip_path.name}")
    return extracted


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

SOURCES = [
    # (subdir, human label, resolver, min expected unzipped files)
    ("ncci_ptp", "NCCI PTP edits (Practitioner + Hospital Outpatient)", resolve_ptp, 8),
    ("mue", "MUE tables (Practitioner / Outpatient Hospital / DME)", resolve_mue, 3),
    ("hcpcs2", "HCPCS Level II code set", resolve_hcpcs, 1),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="re-download even if files exist")
    ap.add_argument("--quarter", default=None, help="pin a quarter like 2026q3 (default: latest available)")
    ap.add_argument("--keep-zips", action="store_true", help="keep the downloaded .zip files after extracting")
    args = ap.parse_args()

    want = _pin(args.quarter)
    sess = _session()
    DATA_CMS.mkdir(parents=True, exist_ok=True)

    summary: dict[str, list[Path]] = {}
    problems: list[str] = []

    for subdir, label, resolver, min_files in SOURCES:
        dest = DATA_CMS / subdir
        print(f"\n=== {label} -> data/cms/{subdir}/ ===")
        try:
            q, urls = resolver(sess, want)
        except SystemExit as e:
            problems.append(str(e))
            print(f"    ERROR: {e}")
            continue
        print(f"    quarter selected: {q[0]}Q{q[1]}  ({len(urls)} zip(s))")
        unzipped: list[Path] = []
        for url in urls:
            try:
                zp = download(sess, url, dest, args.force)
                unzipped += unzip(zp, dest)
                if not args.keep_zips:
                    zp.unlink(missing_ok=True)
            except SystemExit as e:
                problems.append(f"{subdir}: {e}")
                print(f"    ERROR: {e}")
        # Verify
        data_files = [
            p for p in dest.glob("*")
            if p.is_file() and p.suffix.lower() in {".xlsx", ".csv", ".txt"} and p.stat().st_size > 0
        ]
        summary[subdir] = sorted(data_files)
        if len(data_files) < min_files:
            problems.append(
                f"{subdir}: expected >= {min_files} non-empty data files, found {len(data_files)}"
            )

    # ---- Report ----
    print("\n" + "=" * 70)
    print("DOWNLOAD SUMMARY")
    print("=" * 70)
    for subdir, _, _, _ in SOURCES:
        files = summary.get(subdir, [])
        print(f"\ndata/cms/{subdir}/  ({len(files)} non-empty data file(s)):")
        for p in files:
            print(f"    {p.name}  [{p.stat().st_size:,} bytes]")

    if problems:
        print("\n" + "!" * 70)
        print("PROBLEMS / MISSING:")
        for p in problems:
            print(f"  - {p}")
        print("!" * 70)
        return 1

    print("\nAll three CMS sources downloaded and verified non-empty. ✅")
    print("Reminder: data/ is git-ignored — do NOT commit these tables (AMA-licensed PTP content).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
