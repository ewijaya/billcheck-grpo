#!/usr/bin/env python3
"""SFT cold-start: teach the student to EMIT correct flags before GRPO (docs/SPEC.md §5).

Why this exists (the Phase-3 finding): GRPO can only reinforce behaviours that already
appear in the model's rollouts. A frozen base that never produces a correct flag gives GRPO
nothing to reward, so 50-step GRPO collapsed to the never-flag mode (reward/mean rose only
by learning format + restraint, recall stayed 0). SFT on the labelled bills seeds the
detection behaviour; GRPO then sharpens precision/recall on top.

Data: data/bills/train.jsonl — each row becomes a chat example
    system + user(rendered bill)  ->  assistant({"flags": [...]})  (gold = engine labels)
Clean bills teach restraint ({"flags": []}); error bills teach the four detections.
Numbers-only throughout (docs/LICENSING.md).

Usage:
    source ~/.secrets
    python scripts/sft_coldstart.py --model e4b --epochs 2 --out out/billcheck-sft
    # then GRPO from the SFT checkpoint:
    python scripts/train_grpo.py --model e4b --resume-adapter out/billcheck-sft ...
    # and measure:
    python scripts/evaluate.py --model e4b --adapter out/billcheck-sft --split test
"""

from __future__ import annotations

import unsloth  # noqa: F401  (isort: skip — must precede transformers/trl)
from unsloth import FastModel

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from billcheck_prompt import build_messages, target_completion  # noqa: E402

MODELS = {
    "e2b": "unsloth/gemma-3-1b-it",
    "e4b": "unsloth/gemma-3-4b-it",
}
DATA_DIR = REPO_ROOT / "data" / "bills"


def build_dataset(path: Path, tokenizer):
    """Each bill -> a full chat (system+user+assistant) rendered to one text field.

    The assistant turn is the gold {"flags": [...]} JSON (engine labels). We train on the
    full templated text; SFTTrainer masks the prompt and learns only the completion when a
    response template is set — but for a short cold-start, training on the full text is fine
    and simpler, since the prompt is identical across examples."""
    from datasets import Dataset

    texts = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        messages = build_messages(rec["bill"]) + [
            {"role": "assistant", "content": target_completion(rec["flags"])},
        ]
        texts.append(tokenizer.apply_chat_template(messages, tokenize=False))
    return Dataset.from_list([{"text": t} for t in texts])


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", choices=list(MODELS), default="e4b")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=2e-4, help="standard SFT LoRA LR")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--logging-steps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "out" / "billcheck-sft")
    args = ap.parse_args()

    use_wandb = bool(os.environ.get("WANDB_API_KEY"))
    report_to = "wandb" if use_wandb else "none"
    if use_wandb:
        os.environ.setdefault("WANDB_PROJECT", "billcheck-grpo")
    print(f"Logging backend: report_to={report_to!r}", flush=True)

    model_tag = MODELS[args.model]
    print(f"Loading student: {model_tag}", flush=True)
    model, tokenizer = FastModel.from_pretrained(
        model_name=model_tag,
        max_seq_length=args.max_seq_len,
        load_in_4bit=True,
        fast_inference=False,   # SFT only; no vLLM rollouts needed
        max_lora_rank=args.lora_r,
    )
    model = FastModel.get_peft_model(
        model,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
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

    ds = build_dataset(DATA_DIR / "train.jsonl", tokenizer)
    print(f"SFT examples: {len(ds)}", flush=True)

    from trl import SFTConfig, SFTTrainer

    cfg = SFTConfig(
        output_dir=str(args.out),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.logging_steps,
        save_strategy="epoch",
        seed=args.seed,
        report_to=report_to,
        dataset_text_field="text",
        max_length=args.max_seq_len,
    )
    trainer = SFTTrainer(model=model, processing_class=tokenizer, args=cfg, train_dataset=ds)

    print("Starting SFT cold-start…", flush=True)
    trainer.train()

    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.out))
    tokenizer.save_pretrained(str(args.out))
    print(f"Saved SFT LoRA -> {args.out}", flush=True)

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
