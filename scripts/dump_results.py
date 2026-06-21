#!/usr/bin/env python3
"""Archive a frontier baseline run into a committed, auditable results/ artifact.

The per-bill model responses live in the git-IGNORED cache (out/.claude-cache/); the headline
numbers therefore aren't auditable from the repo alone. This reads that cache (no re-querying)
and writes a COMMITTED artifact under results/ so anyone can audit exactly what each frontier
model saw and produced, and recompute the metrics — without a Claude/OpenAI subscription.

Writes two files per (provider, model, split):
  results/baseline_<provider>_<model>_<split>.jsonl    one row per bill: the rendered prompt,
       the raw response, the parsed flags, the engine truth, and per-bill tp/fp/fn.
  results/baseline_<provider>_<model>_<split>.summary.json   the aggregate metrics + run meta.

Usage:
    python scripts/dump_results.py --provider claude --model sonnet --split test \
        --model-id claude-sonnet-4-6 --cli "Claude Code CLI 2.1.185"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from billcheck_reward import parse_flags  # noqa: E402
from billcheck_prompt import extract_json  # noqa: E402
from baseline_claude import build_prompt, cache_path  # noqa: E402
from eval_metrics import evaluate, load_rows, truth_keys  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results"


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--provider", required=True, choices=["claude", "codex"])
    ap.add_argument("--model", required=True, help="model alias used at run time (e.g. sonnet)")
    ap.add_argument("--split", default="test", choices=["test", "val", "sanity", "train"])
    ap.add_argument("--model-id", default="", help="exact pinned id (e.g. claude-sonnet-4-6)")
    ap.add_argument("--cli", default="", help="CLI version string for the run")
    ap.add_argument("--limit", type=int, default=0,
                    help="archive only the first N bills (match a --limit run; 0 = all)")
    args = ap.parse_args()

    rows = load_rows(args.split)
    if args.limit:
        rows = rows[: args.limit]
    completions: list[str] = []
    records: list[dict] = []
    missing = 0

    for i, rec in enumerate(rows):
        prompt = build_prompt(rec["bill"])
        cp = cache_path(args.provider, args.model, args.split, i, prompt)
        resp = cp.read_text() if cp.exists() else ""
        if not cp.exists():
            missing += 1
        completions.append(resp)

        flags, ok = parse_flags(extract_json(resp))
        pred = {(f.type, tuple(sorted(f.lines))) for f in flags} if ok else set()
        truth = truth_keys(rec["flags"])
        records.append({
            "idx": i,
            "label": rec["label"],
            "prompt": prompt,
            "response": resp,
            "format_ok": ok,
            "pred_flags": [{"type": t, "lines": list(l)} for t, l in sorted(pred)],
            "truth_flags": [{"type": t, "lines": list(l)} for t, l in sorted(truth)],
            "tp": len(pred & truth),
            "fp": len(pred - truth),
            "fn": len(truth - pred),
        })

    overall, per_type = evaluate(completions, rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    slice_tag = f"_n{args.limit}" if args.limit else ""
    stem = f"baseline_{args.provider}_{args.model}_{args.split}{slice_tag}"

    jsonl = RESULTS_DIR / f"{stem}.jsonl"
    with open(jsonl, "w") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")

    summary = {
        "provider": args.provider,
        "model_alias": args.model,
        "model_id": args.model_id,
        "cli": args.cli,
        "split": args.split,
        "bills": overall.n,
        "missing_responses": missing,
        "precision": round(overall.precision(), 4),
        "recall": round(overall.recall(), 4),
        "f1": round(overall.f1(), 4),
        "hallucination_per_clean_bill": round(overall.hallucination_rate(), 4),
        "format_rate": round(overall.format_rate(), 4),
        "tp": overall.tp, "fp": overall.fp, "fn": overall.fn,
        "per_type": {t: {"p": round(m.precision(), 4), "r": round(m.recall(), 4),
                         "f1": round(m.f1(), 4), "tp": m.tp, "fp": m.fp, "fn": m.fn}
                     for t, m in per_type.items() if m.tp + m.fp + m.fn},
    }
    (RESULTS_DIR / f"{stem}.summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"Wrote {jsonl} ({len(records)} bills, {missing} missing responses)")
    print(f"  P={summary['precision']} R={summary['recall']} F1={summary['f1']} "
          f"halluc={summary['hallucination_per_clean_bill']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
