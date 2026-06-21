#!/usr/bin/env python3
"""Minimal demo for billcheck-grpo (docs/DELIVERABLES.md item 5).

Paste a SYNTHETIC itemized bill (JSON lines, code NUMBERS only) -> the deterministic CMS
rules engine flags provable errors and names the public rule each one violates. No model, no
GPU, no network: this is the same `detect_violations` oracle that backs the training reward,
so every flag shown is provable by table lookup.

⚠️ Research artifact — NOT for clinical, billing, or payment use. Synthetic/example bills only,
no real PHI, code-numbers-only (no AMA CPT descriptor text).

Run:
    python app/demo.py                 # serves http://127.0.0.1:7860
    python app/demo.py --port 8000
    python app/demo.py --selftest      # no server: run the sample bill and print flags
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from billcheck_reward import Bill, RULE_FOR_TYPE, detect_violations, load_tables_cached

# A SYNTHETIC sample bill (numbers only) with deliberate provable errors:
#   lines 1 & 3 are an exact duplicate; line 1/3 units exceed the MUE cap.
SAMPLE_BILL = [
    {"line_id": 1, "code": "82947", "units": 9, "charge": 75.00, "date_of_service": "2026-02-26"},
    {"line_id": 2, "code": "93463", "units": 1, "charge": 260.00, "date_of_service": "2026-02-16"},
    {"line_id": 3, "code": "82947", "units": 9, "charge": 75.00, "date_of_service": "2026-02-26"},
    {"line_id": 4, "code": "ZZ999", "units": 1, "charge": 50.00, "date_of_service": "2026-03-01"},
]

DISCLAIMER = (
    "Research artifact — NOT for clinical, billing, or payment decisions. "
    "Synthetic/example bills only, no real PHI. Operates on CPT/HCPCS code numbers only "
    "(no AMA descriptor text). Flags are checked against public CMS rule tables."
)

# Plain-language label for each rule tag (no AMA descriptor text — these describe the RULE).
RULE_BLURB = {
    "DUPLICATE": "Exact-duplicate line (same code + modifier + date billed twice).",
    "MUE": "Units exceed the code's CMS Medically Unlikely Edit (MUE) cap.",
    "CODE-VALIDITY": "Code is not in the valid HCPCS/CPT code set.",
    "NCCI-PTP": "Code pair is an active CMS NCCI Procedure-to-Procedure edit (unbundling).",
}

_TABLES = None


def tables():
    global _TABLES
    if _TABLES is None:
        _TABLES = load_tables_cached()
    return _TABLES


def check_bill(rows: list[dict]) -> list[dict]:
    """Run the engine; return a JSON-able list of flags (type, lines, rule, detail, blurb)."""
    flags = detect_violations(Bill.from_dicts(rows), tables())
    return [
        {"type": f.type, "lines": list(f.lines), "rule": f.rule,
         "detail": f.detail, "blurb": RULE_BLURB.get(f.rule, "")}
        for f in flags
    ]


# ---------------------------------------------------------------------------
# Flask app (kept tiny; HTML is inline so the demo is one self-contained file)
# ---------------------------------------------------------------------------

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>billcheck — provable bill-error demo</title>
<style>
 body{{font-family:-apple-system,Segoe UI,Roboto,sans-serif;max-width:820px;margin:2rem auto;padding:0 1rem;color:#1a1a1a}}
 h1{{font-size:1.4rem;margin-bottom:.2rem}} .sub{{color:#555;margin-top:0}}
 .disclaimer{{background:#fff4e5;border:1px solid #f0c36d;border-radius:8px;padding:.7rem 1rem;font-size:.85rem;color:#7a4f01;margin:1rem 0}}
 textarea{{width:100%;height:190px;font-family:ui-monospace,Menlo,monospace;font-size:.85rem;padding:.6rem;border:1px solid #ccc;border-radius:8px;box-sizing:border-box}}
 button{{background:#0d6efd;color:#fff;border:0;border-radius:8px;padding:.6rem 1.2rem;font-size:.95rem;cursor:pointer;margin-top:.6rem}}
 .flag{{border:1px solid #e0a3a3;background:#fdecec;border-radius:8px;padding:.6rem .9rem;margin:.5rem 0}}
 .flag .t{{font-weight:600;color:#b02a37;text-transform:uppercase;font-size:.8rem;letter-spacing:.03em}}
 .rule{{display:inline-block;background:#222;color:#fff;border-radius:4px;padding:.05rem .4rem;font-size:.72rem;font-family:ui-monospace,monospace}}
 .clean{{border:1px solid #9fcf9f;background:#eafaea;border-radius:8px;padding:.7rem 1rem;color:#1d6b1d}}
 .det{{color:#555;font-size:.85rem;margin-top:.25rem}} .err{{color:#b02a37}}
</style></head>
<body>
 <h1>billcheck — provable medical-bill error demo</h1>
 <p class="sub">Paste a synthetic itemized bill (JSON lines, code numbers only). The deterministic
 CMS rules engine flags <b>provable</b> errors and names the public rule each violates.</p>
 <div class="disclaimer">⚠️ {disclaimer}</div>
 <form method="post" action="/check">
   <textarea name="bill">{bill}</textarea>
   <div><button type="submit">Check bill</button>
   <button type="submit" name="sample" value="1" formnovalidate>Load sample</button></div>
 </form>
 {result}
 <p class="sub" style="margin-top:2rem;font-size:.8rem">Engine: <code>billcheck_reward.detect_violations</code>
 over public CMS NCCI / MUE / HCPCS tables — the same oracle that backs the GRPO reward.</p>
</body></html>"""


def render_result(flags: list[dict] | None, error: str | None) -> str:
    if error:
        return f'<div class="flag"><span class="t err">input error</span><div class="det">{error}</div></div>'
    if flags is None:
        return ""
    if not flags:
        return '<div class="clean">✓ No provable errors found — this bill is clean.</div>'
    out = [f'<h3>{len(flags)} provable error(s) flagged</h3>']
    for f in flags:
        lines = ", ".join(str(x) for x in f["lines"])
        out.append(
            f'<div class="flag"><span class="t">{f["type"]}</span> '
            f'&nbsp;<span class="rule">{f["rule"]}</span>'
            f'<div class="det">lines {lines} — {f["detail"]}</div>'
            f'<div class="det">{f["blurb"]}</div></div>'
        )
    return "\n".join(out)


def make_app():
    from flask import Flask, request

    app = Flask(__name__)

    @app.route("/")
    def index():
        return PAGE.format(disclaimer=DISCLAIMER,
                           bill=json.dumps(SAMPLE_BILL, indent=2), result="")

    @app.route("/check", methods=["POST"])
    def check():
        if request.form.get("sample"):
            return PAGE.format(disclaimer=DISCLAIMER,
                               bill=json.dumps(SAMPLE_BILL, indent=2), result="")
        raw = request.form.get("bill", "")
        try:
            rows = json.loads(raw)
            if not isinstance(rows, list):
                raise ValueError("expected a JSON list of line items")
            flags, err = check_bill(rows), None
        except Exception as e:  # noqa: BLE001 — surface any parse/shape error to the user
            flags, err = None, f"{type(e).__name__}: {e}"
        return PAGE.format(disclaimer=DISCLAIMER, bill=raw or json.dumps(SAMPLE_BILL, indent=2),
                           result=render_result(flags, err))

    return app


def selftest() -> int:
    print("DISCLAIMER:", DISCLAIMER, "\n")
    print("Sample bill:")
    print(json.dumps(SAMPLE_BILL, indent=2))
    flags = check_bill(SAMPLE_BILL)
    print(f"\n{len(flags)} provable error(s) flagged:")
    for f in flags:
        print(f"  [{f['rule']:<13}] {f['type']:<12} lines {f['lines']} — {f['detail']}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--selftest", action="store_true",
                    help="run the sample bill through the engine and print flags (no server)")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    app = make_app()
    print(f"billcheck demo on http://{args.host}:{args.port}  (Ctrl-C to stop)", flush=True)
    app.run(host=args.host, port=args.port, debug=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
