# INFRA — billcheck-grpo (AWS)

Instance sizing + setup for the GRPO training run. Status: Draft v1 · 2026-06-19.
You'll clone this repo onto the instance and run the pipeline there.

---

## 1. What the workload needs

- **GRPO fine-tuning of a small (~2–4B) model with Unsloth** (LoRA/QLoRA). Unsloth's selling point is
  ~70% less VRAM, so this is deliberately a *single-GPU* job, not multi-node.
- GRPO adds **rollout/generation memory** on top of LoRA training, so size up from the inference
  footprint. Unsloth docs publish inference/LoRA VRAM, **not** GRPO VRAM — treat the table below as a
  starting estimate and confirm on first run.

## 2. Recommended AWS instances (single GPU)

| Tier | Instance | GPU | VRAM | Fits | Use when |
|---|---|---|---|---|---|
| **Budget / start here** | `g6.xlarge` or `g5.xlarge` | 1× L4 (g6) / A10G (g5) | 24 GB | Gemma-4 **E2B**, likely **E4B** | First runs, data-pipeline dev, cheapest path. **Recommended start.** |
| **Comfortable** | `g6e.xlarge` | 1× L40S | 48 GB | E4B comfortably, headroom for larger G / longer ctx | If 24 GB is tight under GRPO rollouts |
| **Headroom / fallback model** | `p4d.24xlarge` (1 GPU slice) or `g6e.12xlarge` | A100 40GB / L40S | 40–48 GB | Qwen3.6-27B fallback (only if small models plateau) | Only if you must scale the student up |

**Recommendation:** start on **`g6.xlarge` (L4, 24GB)** with **Gemma-4 E2B**, get the reward loop +
data pipeline working end-to-end cheaply, then move to **E4B** (stay on 24GB if it fits, else
`g6e.xlarge` 48GB). Reserve the big instances for a Qwen-27B fallback you probably won't need.

> ⚠️ Do **not** provision a GLM-5.2-class machine. GLM-5.2 (744B) is **not** the student — it's
> inference-only (≥223GB even at 1-bit) and isn't required for M1 at all (the reward is the rules
> engine, not a model). Only spin up something large if you deliberately want GLM as an *optional*
> synthetic-data teacher — separate, short-lived, and not on the critical path.

## 3. Storage

- **EBS gp3, ~150–250 GB.** Holds: CMS tables (small), the generated dataset (modest, text),
  base-model weights (a few GB for a 2–4B model in 4-bit), checkpoints, logs.
- `data/` and `out/` are git-ignored; keep them on the instance / S3, never in the repo.
- Optional **S3 bucket** for dataset + final weights staging before HuggingFace upload.

## 4. Software setup (on the instance)

```bash
# Deep Learning AMI (Ubuntu) or a clean CUDA box
# 1. clone (private repo)
git clone https://github.com/ewijaya/billcheck-grpo.git
cd billcheck-grpo

# 2. python env
python -m venv .venv && source .venv/bin/activate
pip install -U pip

# 3. Unsloth + training stack (pin versions at build time)
pip install unsloth vllm trl transformers datasets accelerate
pip install pandas openpyxl   # for parsing CMS .xlsx tables
# (requirements.txt to be added with pinned versions)

# 4. sanity: GPU visible
python -c "import torch; print(torch.cuda.get_device_name(0))"
```

## 4a. Credentials (never commit these)

Two env vars are needed for the model-fetch / upload / tracking steps. **They live in `~/.secrets`
(outside the repo), not in any tracked file.** `source` it before running a phase that needs them:

```bash
source ~/.secrets   # sets the vars below for the current shell
```

`~/.secrets` should contain:

```bash
export HF_TOKEN=...          # HuggingFace: model pull (Phase 3), dataset+weights upload (Phase 5)
export WANDB_API_KEY=...     # Weights & Biases: optional experiment tracking (Phase 3)
```

| Var | Needed for | Phase |
|---|---|---|
| `HF_TOKEN` | pull the Gemma-4 base model; push the dataset + final weights to HF | 3, 5 |
| `WANDB_API_KEY` | log GRPO reward curves to wandb (optional — skip if not tracking) | 3 |

> ⚠️ **Never** put token values in the repo — not in code, docs, configs, or git history. The repo
> only documents *which* vars exist and that they come from `~/.secrets`. Scripts read them from the
> environment (`os.environ["HF_TOKEN"]`), never from a checked-in file. (`data/`, `out/`, `.env`,
> `*.key`, and `.secrets` are git-ignored.)

## 5. Cost discipline

- **Spot instances** for training (GRPO runs are restartable from checkpoints) → large savings.
- **Stop, don't terminate**, between sessions to keep the EBS volume + setup.
- The whole point of the project is *small-model / single-GPU* — if you find yourself reaching for
  multi-GPU or a 40GB+ box for a 4B model, something's wrong (check seq-len, batch, num-generations).

## 6. Open infra questions (see DECISIONS.md)

- Exact instance once E2B-vs-E4B and GRPO rollout memory are measured on a first run.
- Whether to generate the dataset locally (cheap CPU) and only use the GPU box for training.
- Region / quota: GPU instances often need a quota increase request — do this early.
