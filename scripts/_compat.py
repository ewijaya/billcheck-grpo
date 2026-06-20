"""Version-compat shims for the training/eval stack. Import FIRST (before peft loads).

peft (this version) imports `EmbeddingParallel` from
`transformers.integrations.tensor_parallel` inside `_maybe_shard_state_dict_for_tp`, but the
installed transformers dropped that symbol — so any peft `load_adapter` (resuming an SFT
adapter, reloading a merged model saved as an adapter) raises ImportError. We run single-GPU,
so tensor-parallel sharding is a no-op; we only need the name to RESOLVE. Alias it to an
existing parallel-style class so the import succeeds and the (TP-plan-gated) sharding path
stays inert.
"""

from __future__ import annotations


def patch_tensor_parallel() -> None:
    try:
        import transformers.integrations.tensor_parallel as tp
    except Exception:
        return
    if hasattr(tp, "EmbeddingParallel"):
        return
    # Any ParallelLayer subclass works as a stand-in; the sharding code only runs when the
    # model has an _hf_tp_plan (never, on single GPU), so the alias is never actually used.
    stand_in = getattr(tp, "RowwiseParallel", None) or getattr(tp, "ColwiseParallel", None)
    if stand_in is not None:
        tp.EmbeddingParallel = stand_in


patch_tensor_parallel()
