#!/usr/bin/env python3
"""GRPO fine-tune a small student LLM against the billcheck rules-engine reward.

Implements docs/SPEC.md §5 (model) + §6 (GRPO config). The reward is the deterministic
src/billcheck_reward.score() — no LLM judge, no labels beyond the engine's own output.

What it does:
  1. Loads a small Gemma student (E2B default, E4B optional) via Unsloth + LoRA.
  2. Builds prompts from the Phase-2 dataset (data/bills/*.jsonl): each bill is rendered
     as compact text; the model must emit {"flags": [...]} JSON (SPEC §2 contract).
  3. Wires score() as the GRPO reward. The reward fn also accumulates TP/FP/FN and pushes
     them (+reward/mean) to W&B when WANDB_API_KEY is set, else just stdout (SPEC §6).
  4. Trains and writes a LoRA checkpoint to out/.

Logging (SPEC §6): report_to="wandb" if os.environ.get("WANDB_API_KEY") else "none".
TRL logs reward/mean + KL per step automatically; we add billcheck/tp,fp,fn,format_ok.

Usage:
    source ~/.secrets                       # so WANDB_API_KEY / HF_TOKEN are set
    python scripts/train_grpo.py --max-steps 50          # smoke run
    python scripts/train_grpo.py --model e4b --max-steps 500 --out out/billcheck-e4b

Constraint: single GPU. data/ and out/ are git-ignored — never commit weights or data.
"""

from __future__ import annotations

# Unsloth must be imported before transformers/trl for its patches to take effect.
import unsloth  # noqa: F401  (isort: skip)
from unsloth import FastModel

import argparse
import json
import os
import sys
from collections import deque
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import _compat  # noqa: E402,F401  (peft/transformers tensor_parallel shim; import early)
from billcheck_reward import Bill, Flag, RewardWeights, score  # noqa: E402
from billcheck_prompt import (  # noqa: E402
    SYSTEM_PROMPT,
    build_messages,
    extract_json as _extract_json,
    render_bill,
)

# Model tags (SPEC §5). The spec names the small Gemma students "E2B/E4B"; the gemma-3n
# E2B/E4B checkpoints are multimodal (siglip vision tower) and Unsloth's fast vLLM path
# rejects them ("Fast inference is only supported for ... Gemma3 among vision models").
# Since the task is numbers-only text rule-following, we use the text Gemma-3 students,
# which ARE vLLM-supported: gemma-3-4b fills the ~4B "E4B" slot, gemma-3-1b the small one.
MODELS = {
    "e2b": "unsloth/gemma-3-1b-it",   # small text student (recommended start, INFRA §2)
    "e4b": "unsloth/gemma-3-4b-it",   # ~4B target student (SPEC §5)
}
DATA_DIR = REPO_ROOT / "data" / "bills"


def load_split(path: Path, tokenizer) -> list[dict]:
    """Read a JSONL split into GRPO rows: prompt (chat-templated) + carry-through columns.

    Extra columns (bill_rows, truth_json) are forwarded by TRL into the reward fn as kwargs.
    """
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        prompt = tokenizer.apply_chat_template(
            build_messages(rec["bill"]), tokenize=False, add_generation_prompt=True
        )
        rows.append(
            {
                "prompt": prompt,
                "bill_rows": rec["bill"],
                "truth_json": json.dumps(rec["flags"]),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Reward: the rules engine. Also accumulates TP/FP/FN for logging.
# ---------------------------------------------------------------------------

class RewardLogger:
    """Wraps score() as a GRPO reward fn and tracks a TRAILING window of TP/FP/FN/format
    for logging. The window evicts old samples (deque maxlen), so the printed reward/mean
    reflects *recent* policy quality — making the first-step vs last-step trend honest
    rather than a cumulative average dominated by noisy warmup steps."""

    # TRL identifies reward funcs by __name__ (used as the per-func log key).
    __name__ = "billcheck_reward"

    def __init__(self, weights: RewardWeights, use_wandb: bool, window: int = 64):
        self.weights = weights
        self.use_wandb = use_wandb
        self.tp = deque(maxlen=window)
        self.fp = deque(maxlen=window)
        self.fn = deque(maxlen=window)
        self.fmt = deque(maxlen=window)
        self.rew = deque(maxlen=window)
        self._step = 0

    def _truth(self, truth_json: str) -> list[Flag]:
        return [
            Flag(type=f["type"], lines=tuple(f["lines"]),
                 rule=f.get("rule", ""), detail=f.get("detail", ""))
            for f in json.loads(truth_json)
        ]

    def __call__(self, prompts, completions, bill_rows=None, truth_json=None, **kwargs):
        rewards: list[float] = []
        for i, comp in enumerate(completions):
            text = comp if isinstance(comp, str) else comp[-1]["content"]
            bill = Bill.from_dicts(bill_rows[i])
            truth = self._truth(truth_json[i])
            br = score(bill, _extract_json(text), truth=truth, weights=self.weights)
            rewards.append(float(br.reward))
            self.tp.append(br.true_positives)
            self.fp.append(br.false_positives)
            self.fn.append(br.false_negatives)
            self.fmt.append(1.0 if br.format_ok else 0.0)
            self.rew.append(float(br.reward))

        self._step += 1
        self._log()
        return rewards

    def _mean(self, d: deque) -> float:
        return sum(d) / len(d) if d else 0.0

    def _log(self) -> None:
        metrics = {
            "billcheck/reward_mean": self._mean(self.rew),
            "billcheck/tp": self._mean(self.tp),
            "billcheck/fp": self._mean(self.fp),
            "billcheck/fn": self._mean(self.fn),
            "billcheck/format_ok": self._mean(self.fmt),
        }
        if self.use_wandb:
            try:
                import wandb
                if wandb.run is not None:
                    wandb.log(metrics)
            except Exception:
                pass
        # Always echo to stdout — the Phase-3 exit proof is the stdout reward trend (SPEC §6).
        print(
            f"[reward] batch {self._step:>4} | reward/mean {metrics['billcheck/reward_mean']:+.3f} "
            f"| TP {metrics['billcheck/tp']:.2f} FP {metrics['billcheck/fp']:.2f} "
            f"FN {metrics['billcheck/fn']:.2f} | fmt {metrics['billcheck/format_ok']:.2f}",
            flush=True,
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", choices=list(MODELS), default="e2b", help="student size (SPEC §5)")
    ap.add_argument("--max-steps", type=int, default=50, help="GRPO steps (50 = smoke run)")
    ap.add_argument("--num-generations", type=int, default=8, help="GRPO group size G (SPEC §6)")
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--max-completion-len", type=int, default=512)
    ap.add_argument("--lr", type=float, default=5e-6, help="conservative RL LR (SPEC §6)")
    ap.add_argument("--warmup-ratio", type=float, default=0.03,
                    help="LR warmup fraction; keep small for short smoke runs so the few "
                         "steps actually train rather than ramp")
    ap.add_argument("--reward-window", type=int, default=64,
                    help="trailing window (#samples) for the logged reward/mean trend")
    # Reward weights (SPEC §3, tunable §8). Defaults match RewardWeights(). Raise --w-fn
    # above --w-format to punish the never-flag collapse (a missed error becomes net-negative).
    ap.add_argument("--w-format", type=float, default=1.0)
    ap.add_argument("--w-tp", type=float, default=1.0)
    ap.add_argument("--w-fp", type=float, default=1.5)
    ap.add_argument("--w-fn", type=float, default=1.0)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=8, help="per-device prompts; >= G")
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--logging-steps", type=int, default=1)
    ap.add_argument("--save-steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "out" / "billcheck-grpo")
    ap.add_argument("--no-vllm", action="store_true", help="disable vLLM fast generation")
    ap.add_argument("--resume-adapter", type=str, default=None,
                    help="path to a STANDALONE merged SFT base (with config.json), produced by "
                         "scripts/merge_sft.py. GRPO attaches a fresh LoRA on top, so it "
                         "sharpens the SFT policy rather than restarting from the raw base.")
    args = ap.parse_args()

    # --- logging backend (SPEC §6) -------------------------------------
    use_wandb = bool(os.environ.get("WANDB_API_KEY"))
    report_to = "wandb" if use_wandb else "none"
    if use_wandb:
        os.environ.setdefault("WANDB_PROJECT", "billcheck-grpo")
    print(f"Logging backend: report_to={report_to!r}", flush=True)

    # --- optional SFT->GRPO handoff: merge the SFT LoRA into the base ---
    # vLLM holds its own copy of the base weights and can't merge a PEFT adapter in-place,
    # so we merge in a SEPARATE non-vLLM load first (save_pretrained_merged -> 16-bit base),
    # free it, then load that merged base with vLLM for GRPO. GRPO trains a fresh LoRA on top.
    # --resume-adapter points at a STANDALONE merged base (produced by scripts/merge_sft.py
    # — a true merge_and_unload, not an adapter dir). We load it as a plain base so the
    # Unsloth get_peft_model below attaches a fresh GRPO LoRA the way the vLLM rollout sync
    # (load_lora) expects. Continuing the SFT policy = GRPO on top of the SFT-merged weights.
    model_tag = MODELS[args.model]
    if args.resume_adapter:
        merged = Path(args.resume_adapter)
        if not (merged / "config.json").exists():
            raise SystemExit(
                f"--resume-adapter must be a STANDALONE merged base dir (with config.json). "
                f"'{merged}' looks like a raw adapter — run scripts/merge_sft.py first:\n"
                f"  python scripts/merge_sft.py --adapter {merged} --out out/billcheck-sft-merged"
            )
        print(f"Resuming from merged SFT base: {merged}", flush=True)
        model_tag = str(merged)

    # --- model (Unsloth + LoRA, SPEC §5) -------------------------------
    print(f"Loading student: {model_tag}", flush=True)
    model, tokenizer = FastModel.from_pretrained(
        model_name=model_tag,
        max_seq_length=args.max_seq_len,
        load_in_4bit=True,
        fast_inference=not args.no_vllm,   # vLLM rollouts
        max_lora_rank=args.lora_r,
        gpu_memory_utilization=0.6,
    )
    # Fresh GRPO LoRA. When resuming, model_tag is the SFT-merged standalone base, so this
    # attaches the GRPO adapter on top of the cold-started weights (the Unsloth way, so the
    # vLLM rollout sync via load_lora is wired up).
    model = FastModel.get_peft_model(
            model,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            # gemma-3-4b is multimodal; with fast_inference (vLLM) only the TEXT layers may be
            # finetuned. We don't touch the vision tower — bills are numbers-only text anyway.
            finetune_vision_layers=False,
            finetune_language_layers=True,
            finetune_attention_modules=True,
            finetune_mlp_modules=True,
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
            use_gradient_checkpointing="unsloth",
            random_state=args.seed,
        )

    # --- data (Phase 2) -------------------------------------------------
    from datasets import Dataset

    train_rows = load_split(DATA_DIR / "train.jsonl", tokenizer)
    print(f"Train rows: {len(train_rows)}", flush=True)
    train_ds = Dataset.from_list(train_rows)

    # --- reward (the rules engine) -------------------------------------
    # SPEC §3 starting weights (w_fp=1.5 >= w_fn=1.0). With the defaults, an error bill left
    # empty scores +1(format) -1(w_fn) = 0 — non-negative, so a model can win by NEVER
    # flagging (the SPEC §3 / R3 "never-flag" collapse). Raising w_fn above w_format makes a
    # miss net-negative, so the model must actually detect to score well. These are explicitly
    # tunable (SPEC §8); --w-fn / --w-fp / --w-format expose them.
    weights = RewardWeights(
        w_format=args.w_format, w_tp=args.w_tp, w_fp=args.w_fp, w_fn=args.w_fn,
    )
    print(f"Reward weights: format={weights.w_format} tp={weights.w_tp} "
          f"fp={weights.w_fp} fn={weights.w_fn}", flush=True)
    reward_fn = RewardLogger(weights, use_wandb=use_wandb, window=args.reward_window)

    # --- GRPO config (SPEC §6) -----------------------------------------
    from trl import GRPOConfig, GRPOTrainer

    cfg = GRPOConfig(
        output_dir=str(args.out),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_generations=args.num_generations,
        max_prompt_length=args.max_seq_len - args.max_completion_len,
        max_completion_length=args.max_completion_len,
        learning_rate=args.lr,
        warmup_ratio=args.warmup_ratio,
        max_steps=args.max_steps,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_strategy="steps",
        temperature=1.0,
        seed=args.seed,
        report_to=report_to,
        log_completions=False,
        use_vllm=not args.no_vllm,
        vllm_mode="colocate" if not args.no_vllm else None,
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[reward_fn],
        args=cfg,
        train_dataset=train_ds,
    )

    print("Starting GRPO…", flush=True)
    trainer.train()

    # --- checkpoint to out/ --------------------------------------------
    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.out))
    tokenizer.save_pretrained(str(args.out))
    print(f"Saved LoRA checkpoint -> {args.out}", flush=True)

    if use_wandb:
        try:
            import wandb
            if wandb.run is not None:
                print(f"W&B run: {wandb.run.url}", flush=True)
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
