"""billcheck_reward — deterministic NCCI/MUE/validity rules-engine reward.

TO BUILD (see docs/SPEC.md §3): score(bill, flags) -> float, using only public CMS
tables and CPT/HCPCS code NUMBERS (never AMA descriptor text, see docs/LICENSING.md).
"""
