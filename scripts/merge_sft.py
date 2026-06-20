#!/usr/bin/env python3
"""Merge an SFT LoRA into a standalone base model (for the SFT→GRPO handoff).

Unsloth's save_pretrained_merged on this stack writes a LoRA *adapter*, not a merged base —
so reloading it re-attaches an adapter and Unsloth's GRPO+vLLM path (which expects to attach
its OWN LoRA and sync it via load_lora) breaks. This script does a TRUE merge with plain
transformers + peft (merge_and_unload) and writes a standalone model dir, so train_grpo.py
loads it as a clean base and get_peft_model attaches a fresh GRPO LoRA the Unsloth way.

Numbers-only / no AMA text — this only moves model weights, no data.

Usage:
    source ~/.secrets
    python scripts/merge_sft.py --base unsloth/gemma-3-4b-it \
        --adapter out/billcheck-sft --out out/billcheck-sft-merged
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import _compat  # noqa: E402,F401  (peft/transformers tensor_parallel shim)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="unsloth/gemma-3-4b-it")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "out" / "billcheck-sft-merged")
    args = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, AutoModelForImageTextToText

    print(f"Loading base (fp16): {args.base}", flush=True)
    # gemma-3-4b is an image-text-to-text model; load the full arch so all weights merge.
    base = AutoModelForImageTextToText.from_pretrained(
        args.base, torch_dtype=torch.float16, device_map="cpu"
    )
    print(f"Attaching adapter: {args.adapter}", flush=True)
    peft_model = PeftModel.from_pretrained(base, args.adapter)
    print("Merging (merge_and_unload)…", flush=True)
    merged = peft_model.merge_and_unload()

    args.out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(args.out), safe_serialization=True)
    AutoProcessor.from_pretrained(args.base).save_pretrained(str(args.out))
    print(f"Saved merged standalone base -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
