"""Reward-function tests: TP/FP/FN accounting, citation bonus, format gate, restraint."""

import json

from billcheck_reward import Bill, Flag, RewardWeights, score


def _bill_mue(tables):
    # one real violation: units over cap on 11111 (cap 2)
    return Bill.from_dicts([
        {"line_id": 1, "code": "11111", "units": 5, "date_of_service": "2026-01-02"},
    ])


def test_perfect_flag_scores_tp_plus_citation(tables):
    bill = _bill_mue(tables)
    out = json.dumps({"flags": [
        {"type": "mue_breach", "lines": [1], "rule": "MUE", "detail": "units 5 > cap 2"},
    ]})
    r = score(bill, out, tables=tables)
    assert r.format_ok
    assert (r.true_positives, r.false_positives, r.false_negatives) == (1, 0, 0)
    assert r.rule_citations_correct == 1
    # w_format 1 + w_tp 1 + w_rule 0.5 = 2.5
    assert r.reward == 2.5


def test_missed_error_is_false_negative(tables):
    bill = _bill_mue(tables)
    r = score(bill, json.dumps({"flags": []}), tables=tables)
    assert (r.true_positives, r.false_positives, r.false_negatives) == (0, 0, 1)
    # 1 (format) - 1 (fn) = 0
    assert r.reward == 0.0


def test_false_flag_on_clean_bill_is_penalized(tables):
    clean = Bill.from_dicts([
        {"line_id": 1, "code": "33333", "units": 1, "date_of_service": "2026-01-02"},
    ])
    r = score(clean, json.dumps({"flags": [
        {"type": "invalid_code", "lines": [1], "rule": "CODE-VALIDITY"},
    ]}), tables=tables)
    assert (r.true_positives, r.false_positives, r.false_negatives) == (0, 1, 0)
    # 1 (format) - 1.5 (fp) = -0.5  ; false flag costs more than a miss (w_fp>w_fn)
    assert r.reward == -0.5


def test_false_positive_penalized_at_least_as_hard_as_miss():
    w = RewardWeights()
    assert w.w_fp >= w.w_fn


def test_clean_bill_empty_flags_scores_positive(tables):
    clean = Bill.from_dicts([
        {"line_id": 1, "code": "33333", "units": 1, "date_of_service": "2026-01-02"},
    ])
    r = score(clean, json.dumps({"flags": []}), tables=tables)
    assert (r.true_positives, r.false_positives, r.false_negatives) == (0, 0, 0)
    assert r.reward == 1.0  # just the format reward — restraint is rewarded


def test_malformed_json_hits_format_floor(tables):
    bill = _bill_mue(tables)
    r = score(bill, "{not valid json", tables=tables)
    assert r.format_ok is False
    assert r.reward == RewardWeights().format_floor  # 0.0


def test_bad_schema_unknown_type_is_malformed(tables):
    bill = _bill_mue(tables)
    r = score(bill, json.dumps({"flags": [{"type": "upcoding", "lines": [1]}]}), tables=tables)
    assert r.format_ok is False


def test_wrong_rule_citation_no_bonus(tables):
    bill = _bill_mue(tables)
    out = json.dumps({"flags": [
        {"type": "mue_breach", "lines": [1], "rule": "DUPLICATE"},  # wrong tag
    ]})
    r = score(bill, out, tables=tables)
    assert r.true_positives == 1
    assert r.rule_citations_correct == 0
    assert r.reward == 2.0  # format + tp, no citation bonus


def test_explicit_truth_labels_used_instead_of_engine(tables):
    # Inject ground truth directly (SPEC §4 path) — no tables needed for truth.
    bill = Bill.from_dicts([{"line_id": 1, "code": "11111", "units": 5}])
    truth = [Flag(type="mue_breach", lines=(1,), rule="MUE")]
    r = score(bill, json.dumps({"flags": [{"type": "mue_breach", "lines": [1], "rule": "MUE"}]}),
              truth=truth)
    assert (r.true_positives, r.false_positives, r.false_negatives) == (1, 0, 0)


def test_duplicate_model_flags_do_not_farm_reward(tables):
    bill = _bill_mue(tables)
    out = json.dumps({"flags": [
        {"type": "mue_breach", "lines": [1], "rule": "MUE"},
        {"type": "mue_breach", "lines": [1], "rule": "MUE"},  # identical -> deduped
    ]})
    r = score(bill, out, tables=tables)
    assert r.true_positives == 1


def test_per_type_cap_limits_tp_credit(tables):
    bill = Bill.from_dicts([
        {"line_id": 1, "code": "99990"},
        {"line_id": 2, "code": "99991"},
        {"line_id": 3, "code": "99992"},
    ])  # three invalid codes -> three real violations
    out = json.dumps({"flags": [
        {"type": "invalid_code", "lines": [1], "rule": "CODE-VALIDITY"},
        {"type": "invalid_code", "lines": [2], "rule": "CODE-VALIDITY"},
        {"type": "invalid_code", "lines": [3], "rule": "CODE-VALIDITY"},
    ]})
    capped = score(bill, out, tables=tables, weights=RewardWeights(per_type_cap=2))
    assert capped.true_positives == 2  # capped at 2 per type
