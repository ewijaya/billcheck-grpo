#!/usr/bin/env python3
"""Phase-4 baseline: Claude (via the Claude Code CLI) zero-shot on the held-out bills.

Tests the PRD "small model >= frontier" claim WITHOUT paying per-token API costs — it shells
out to `claude -p` (print/headless mode), which runs on the local Claude subscription. Each
bill gets ONE zero-shot call with the SAME billcheck prompt the local student sees, and the
result is scored with the SAME eval_metrics as scripts/evaluate.py — so the comparison is fair.

Responses are cached per (model, bill) under out/.claude-cache/ so an interrupted run resumes
for free and reruns cost nothing.

Reproducibility note: this baseline depends on a Claude subscription + the `claude` CLI, so it
is less portable than an API-key baseline — documented honestly as "Claude (CLI, <model>)".
The reward/metrics engine itself stays fully reproducible.

Pinned baseline model IDs (what the reported numbers used):
  - Claude Sonnet : the `sonnet` alias -> claude-sonnet-4-6  (Claude Code CLI 2.1.185)
  - OpenAI GPT-5.5: the `gpt-5.5` alias                       (codex-cli 0.130.0)
The aliases track the current default, so pass the exact id (e.g. --model claude-sonnet-4-6)
to reproduce after a model bump.

Output-format note: `sonnet` follows the "respond with ONE JSON object and nothing else"
contract reliably in headless mode (format rate ~0.99) and is the reported frontier baseline.
`opus` (claude-opus-4-8) in headless CLI mode returns prose reasoning instead of the bare JSON
object — even with --json-schema it still narrates ("No provable billing errors on this line...").
Its score would be a format artifact, not a reasoning comparison, so it is NOT reported as a
zero-shot baseline (excluded, documented in the README). Coercing it into JSON would be a stricter
condition than sonnet/gpt-5.5 got, breaking the apples-to-apples comparison.

Usage:
    python scripts/baseline_claude.py --model sonnet --split test
    python scripts/baseline_claude.py --model sonnet --split test --limit 5   # quick check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from billcheck_prompt import SYSTEM_PROMPT, render_bill  # noqa: E402
from eval_metrics import evaluate, load_rows, print_report  # noqa: E402

CACHE_DIR = REPO_ROOT / "out" / ".claude-cache"


def build_prompt(bill_rows: list[dict]) -> str:
    """One self-contained zero-shot prompt (system instructions + the bill) for `claude -p`."""
    return f"{SYSTEM_PROMPT}\n\n{render_bill(bill_rows)}"


def cache_path(provider: str, model: str, split: str, idx: int, prompt: str) -> Path:
    h = hashlib.sha1(prompt.encode()).hexdigest()[:12]
    return CACHE_DIR / f"{provider}_{model}_{split}_{idx:04d}_{h}.txt"


def call_claude(prompt: str, model: str, timeout: int, retries: int = 2) -> str:
    """Run `claude -p --model M --output-format json`, return the assistant text (.result).

    On rate-limit / timeout / failure, retry with backoff; if it still fails, return "" so the
    bill scores as a format-fail (no flags) rather than crashing the whole run."""
    cmd = ["claude", "-p", "--model", model, "--output-format", "json"]
    for attempt in range(retries + 1):
        try:
            proc = subprocess.run(
                cmd, input=prompt, capture_output=True, text=True, timeout=timeout
            )
            if proc.returncode == 0 and proc.stdout.strip():
                try:
                    obj = json.loads(proc.stdout)
                    if not obj.get("is_error"):
                        return obj.get("result", "")
                except json.JSONDecodeError:
                    return proc.stdout  # fall back to raw text; extract_json handles it
            err = (proc.stderr or proc.stdout or "")[:200]
        except subprocess.TimeoutExpired:
            err = f"timeout after {timeout}s"
        if attempt < retries:
            time.sleep(5 * (attempt + 1))  # backoff for transient rate limits
            print(f"    retry {attempt+1} ({err})", flush=True)
    print(f"    GAVE UP: {err}", flush=True)
    return ""


def call_codex(prompt: str, model: str, timeout: int, retries: int = 1) -> str:
    """Run `codex exec -m M` (OpenAI Codex CLI) zero-shot, return the final message.

    Web search / tools are DISABLED (tools.web_search=false) so this is a pure zero-shot model
    call — same condition as the Claude baseline. Without that, GPT-5.5 'high' researches the
    live CMS tables (~120k tokens/bill) which would be a different, advantaged condition.
    The answer is captured via -o (last message), avoiding the agent's reasoning chatter."""
    out_file = CACHE_DIR / "_codex_last.txt"
    cmd = ["codex", "exec", "-m", model, "--skip-git-repo-check",
           "-c", "tools.web_search=false", "-o", str(out_file)]
    for attempt in range(retries + 1):
        try:
            if out_file.exists():
                out_file.unlink()
            proc = subprocess.run(
                cmd, input=prompt, capture_output=True, text=True, timeout=timeout
            )
            if proc.returncode == 0 and out_file.exists():
                ans = out_file.read_text().strip()
                if ans:
                    return ans
            err = (proc.stderr or proc.stdout or "")[:200]
        except subprocess.TimeoutExpired:
            err = f"timeout after {timeout}s"
        if attempt < retries:
            time.sleep(5 * (attempt + 1))
            print(f"    retry {attempt+1} ({err})", flush=True)
    print(f"    GAVE UP: {err}", flush=True)
    return ""


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--provider", choices=["claude", "codex"], default="claude",
                    help="claude (Claude Code CLI) or codex (OpenAI Codex CLI, e.g. gpt-5.5)")
    ap.add_argument("--model", default="sonnet",
                    help="model: claude->sonnet/opus/haiku or a pinned id like "
                         "claude-sonnet-4-6; codex->gpt-5.5. The 'sonnet' alias resolved to "
                         "claude-sonnet-4-6 for the reported run — pass that exact id to "
                         "reproduce after a model bump.")
    ap.add_argument("--split", choices=["test", "val", "sanity", "train"], default="test")
    ap.add_argument("--limit", type=int, default=0, help="only the first N bills (0 = all)")
    ap.add_argument("--timeout", type=int, default=120, help="per-call timeout (s)")
    ap.add_argument("--no-cache", action="store_true", help="ignore cached responses")
    args = ap.parse_args()

    caller = call_codex if args.provider == "codex" else call_claude

    rows = load_rows(args.split)
    if args.limit:
        rows = rows[: args.limit]
    nclean = sum(1 for r in rows if r["label"] == "clean")
    print(f"Baseline: provider={args.provider} model={args.model} split={args.split} "
          f"bills={len(rows)} (clean {nclean})", flush=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    completions: list[str] = []
    t0 = time.time()
    for i, rec in enumerate(rows):
        prompt = build_prompt(rec["bill"])
        cp = cache_path(args.provider, args.model, args.split, i, prompt)
        if cp.exists() and not args.no_cache:
            completions.append(cp.read_text())
            continue
        out = caller(prompt, args.model, args.timeout)
        cp.write_text(out)
        completions.append(out)
        done = i + 1
        if done % 10 == 0 or done == len(rows):
            rate = done / (time.time() - t0)
            print(f"  {done}/{len(rows)} bills  ({rate:.2f}/s)", flush=True)

    overall, per_type = evaluate(completions, rows)
    print_report(f"{args.provider} (CLI, {args.model}) — zero-shot", overall, per_type)
    return 0


if __name__ == "__main__":
    sys.exit(main())
