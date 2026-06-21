# app/ — billcheck demo

A minimal local demo (DELIVERABLES.md item 5): paste a **synthetic** itemized bill, see the
provable errors flagged with the public CMS rule each one violates.

It runs the deterministic rules engine (`billcheck_reward.detect_violations`) — **no model, no
GPU, no network** — so every flag shown is provable by table lookup, and it works on a CPU box.

> ⚠️ Research artifact — NOT for clinical, billing, or payment use. Synthetic/example bills only,
> no real PHI, code-numbers-only (no AMA CPT descriptor text).

## Run

```bash
# requires: flask + the parsed CMS tables cache (data/cms/.cache/tables.pkl)
python app/demo.py                 # http://127.0.0.1:7860
python app/demo.py --port 8000
python app/demo.py --selftest      # no server — run the sample bill and print flags
```

Prerequisite: the CMS rule-table cache must exist (`data/cms/.cache/tables.pkl`). If it's missing,
build it once via `python scripts/download_cms_tables.py` then any script that calls
`load_tables_cached()` (or the demo will build it on first run, ~3 min).

## What it shows

The pre-filled sample bill has an exact-duplicate line, an over-the-MUE-cap unit count, and an
invalid code — so it flags `DUPLICATE`, `MUE`, and `CODE-VALIDITY`. Edit the JSON and re-check to
explore; a clean bill returns "no provable errors."
