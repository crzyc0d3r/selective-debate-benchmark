"""Offline benchmarks with independent oracle verification and fair baselines.

Run via:
    python -m benchmarks.bench_use_cases --runs 20 --seed 42
    python -m benchmarks.bench_use_cases --runs 20 --seed 42 --json
"""

import argparse
from collections.abc import Callable, Mapping
import json
import math
import time
import tracemalloc
from typing import Any

from debate.benchmark import Case, benchmark
from debate.policies import Decision, PANEL, THRESHOLDS, Trace, replay

from use_cases._validation import (
    CANONICAL_REASONS,
    clamp_unit,
    deep_copy_json,
    mean_float,
    perturb_truth,
    require_float,
    require_int,
    require_sequence,
    safe_ratio,
)
from use_cases.ci_flaky_triage import build_ci_flaky_dataset, run_ci_flaky_triage
from use_cases.clinical_triage_routing import (
    build_clinical_triage_dataset,
    run_clinical_triage_routing,
)
from use_cases.compliance_queue_audit import (
    ComplianceQueueSpec,
    build_compliance_queues,
    run_compliance_queue_audit,
)

_CLINICAL_ACUITY_SEVERITY: dict[str, float] = {
    "A": 5.0,
    "B": 4.0,
    "C": 3.0,
    "D": 2.0,
    "E": 1.0,
}


def independent_plurality(ballot: str) -> tuple[str, int]:
    """Independently compute plurality winner and vote count without debate.policies.tally."""
    if (
        not isinstance(ballot, str)
        or len(ballot) != PANEL
        or any(not ("A" <= ch <= "Z") for ch in ballot)
    ):
        raise ValueError("ballot must contain five uppercase A-Z letters")
    counts: dict[str, int] = {}
    for ch in ballot:
        counts[ch] = counts.get(ch, 0) + 1
    best_label = ""
    best_count = -1
    for label in sorted(counts):
        cnt = counts[label]
        if cnt > best_count:
            best_label = label
            best_count = cnt
    return best_label, best_count


def independent_replay_decision(
    trace: Trace,
    policy: str,
    *,
    limit: int,
    threshold: int | None = None,
    truth: str | None = None,
) -> Decision:
    """Independently recompute a policy decision from raw ballots and verifier flag."""
    if not isinstance(trace, Trace):
        raise ValueError("trace must be a Trace instance")
    require_int(limit, "limit", minimum=0)

    if policy == "oracle-only":
        if not isinstance(truth, str) or len(truth) != 1 or not ("A" <= truth <= "Z"):
            raise ValueError("oracle-only verification requires a valid uppercase A-Z truth")
        seats = list(trace.rounds[0])
        calls = PANEL
        revisions = 0
        max_rev = min(limit, len(trace.rounds) - 1)
        for step in range(1, max_rev + 1):
            unresolved = sum(1 for ch in seats if ch != truth)
            if unresolved == 0:
                break
            calls += unresolved
            revisions += 1
            next_ballot = trace.rounds[step]
            seats = [
                old if old == truth else new
                for old, new in zip(seats, next_ballot)
            ]
        final_ballot = "".join(seats)
        winner, _ = independent_plurality(final_ballot)
        reason = (
            "all locked"
            if sum(1 for ch in final_ballot if ch == truth) == PANEL
            else "oracle replay ended"
        )
        return Decision(winner, revisions, calls, reason)

    if policy not in ("vote", "fixed", "selective"):
        raise ValueError(f"unsupported policy: {policy!r}")
    if policy == "selective":
        if type(threshold) is not int or threshold not in THRESHOLDS.values():
            raise ValueError("selective verification requires threshold in {3, 4, 5}")

    for idx, ballot in enumerate(trace.rounds):
        winner, top_count = independent_plurality(ballot)
        if policy == "vote":
            return Decision(winner, 0, PANEL, "initial vote")
        if policy == "selective" and not trace.verifier:
            return Decision(winner, 0, PANEL, "no verifier")
        if policy == "selective" and threshold is not None and top_count >= threshold:
            return Decision(winner, idx, PANEL * (idx + 1), "consensus")
        if idx >= limit:
            return Decision(winner, idx, PANEL * (idx + 1), "round limit")
        if idx + 1 == len(trace.rounds):
            return Decision(winner, idx, PANEL * (idx + 1), "trace exhausted")
    raise RuntimeError("unreachable empty trace")


def verify_replay_invariants(
    cases: tuple[Case, ...] | list[Case],
    decisions: tuple[Decision, ...] | list[Decision],
    policy: str,
    *,
    limit: int,
    threshold: int | None = None,
) -> dict[str, Any]:
    """Independently verify every decision against raw traces and compute ground-truth metrics."""
    case_seq = require_sequence(cases, "cases")
    dec_seq = require_sequence(decisions, "decisions")
    if len(case_seq) != len(dec_seq):
        raise RuntimeError(
            f"decision count mismatch for {policy}: {len(dec_seq)} != {len(case_seq)}"
        )
    require_int(limit, "limit", minimum=0)

    correct = 0
    corrections = 0
    harmful_flips = 0
    total_calls = 0

    for case, dec in zip(case_seq, dec_seq):
        if not isinstance(case, Case) or not isinstance(dec, Decision):
            raise RuntimeError("verify_replay_invariants requires Case and Decision instances")
        expected = independent_replay_decision(
            case.trace,
            policy,
            limit=limit,
            threshold=threshold,
            truth=case.truth if policy == "oracle-only" else None,
        )
        if dec != expected:
            raise RuntimeError(
                f"replay invariant mismatch for {case.key!r} under {policy!r}: "
                f"got {dec!r}, expected {expected!r}"
            )
        if policy == "selective" and not case.trace.verifier:
            if dec.revisions != 0 or dec.calls != PANEL or dec.reason != "no verifier":
                raise RuntimeError(
                    f"verifier gate violation on {case.key!r}: {dec!r}"
                )
        if policy == "vote" and (dec.revisions != 0 or dec.calls != PANEL):
            raise RuntimeError(
                f"vote baseline invariant violation on {case.key!r}: {dec!r}"
            )

        initial_winner, _ = independent_plurality(case.trace.rounds[0])
        initial_right = initial_winner == case.truth
        final_right = dec.answer == case.truth
        if final_right:
            correct += 1
        if final_right and not initial_right:
            corrections += 1
        if initial_right and not final_right:
            harmful_flips += 1
        total_calls += dec.calls

    total = len(case_seq)
    return {
        "correct": correct,
        "total": total,
        "accuracy": round(clamp_unit(correct / float(total)), 6),
        "corrections": corrections,
        "harmful_flips": harmful_flips,
        "calls": total_calls,
    }


def verify_policy_score_dict(
    cases: tuple[Case, ...] | list[Case],
    decisions: tuple[Decision, ...] | list[Decision],
    reported_score: Mapping[str, Any],
    policy: str,
    *,
    limit: int,
    threshold: int | None = None,
) -> dict[str, Any]:
    """Verify a reported score dict matches independently recomputed ground truth."""
    if not isinstance(reported_score, Mapping):
        raise RuntimeError("reported_score must be a mapping")
    truth_metrics = verify_replay_invariants(
        cases, decisions, policy, limit=limit, threshold=threshold
    )
    for key in ("correct", "total", "corrections", "harmful_flips", "calls"):
        _require_equal_int(
            reported_score.get(key),
            truth_metrics[key],
            f"reported {policy!r} metric {key!r}",
        )
    _require_close_float(
        reported_score.get("accuracy"),
        truth_metrics["accuracy"],
        f"reported {policy!r} accuracy",
        tol=1e-6,
    )
    return truth_metrics


def verify_calibration_and_non_leakage(
    validation_cases: tuple[Case, ...] | list[Case],
    test_cases: tuple[Case, ...] | list[Case],
    reported_threshold: int,
    selective_decisions: tuple[Decision, ...] | list[Decision],
    *,
    limit: int,
) -> None:
    """Independently verify optimal threshold selection and test-label non-leakage."""
    val_seq = require_sequence(validation_cases, "validation_cases")
    test_seq = require_sequence(test_cases, "test_cases")
    dec_seq = require_sequence(selective_decisions, "selective_decisions")
    for item in val_seq:
        if not isinstance(item, Case):
            raise ValueError(
                f"validation_cases must contain only Case instances, got {type(item).__name__}"
            )
    for item in test_seq:
        if not isinstance(item, Case):
            raise ValueError(
                f"test_cases must contain only Case instances, got {type(item).__name__}"
            )
    for item in dec_seq:
        if not isinstance(item, Decision):
            raise ValueError(
                f"selective_decisions must contain only Decision instances, got {type(item).__name__}"
            )
    require_int(limit, "limit", minimum=0)
    if type(reported_threshold) is not int or reported_threshold not in THRESHOLDS.values():
        raise RuntimeError(f"invalid reported threshold: {reported_threshold!r}")

    # Independently evaluate all three stopping thresholds on validation split
    val_candidates: dict[int, tuple[int, int]] = {}
    for p in THRESHOLDS.values():
        val_decs = tuple(
            independent_replay_decision(c.trace, "selective", limit=limit, threshold=p)
            for c in val_seq
        )
        metrics = verify_replay_invariants(
            val_seq, val_decs, "selective", limit=limit, threshold=p
        )
        val_candidates[p] = (metrics["correct"], metrics["calls"])

    expected_threshold = min(
        val_candidates,
        key=lambda p: (-val_candidates[p][0], val_candidates[p][1], p),
    )
    if reported_threshold != expected_threshold:
        raise RuntimeError(
            f"calibration mismatch: reported P={reported_threshold}, "
            f"independent oracle selected P={expected_threshold}"
        )

    # Confirm reported selective decisions match independent test replay
    verify_replay_invariants(
        test_seq, dec_seq, "selective", limit=limit, threshold=reported_threshold
    )

    # Perturb every test label and verify calibration & normal policies remain invariant
    perturbed_test = tuple(
        Case(c.key, Trace(tuple(c.trace.rounds), c.trace.verifier), perturb_truth(c.truth))
        for c in test_seq
    )
    p_clean, _, res_clean = benchmark(val_seq, test_seq, limit=limit)
    p_pert, _, res_pert = benchmark(val_seq, perturbed_test, limit=limit)
    if p_clean != reported_threshold or p_pert != reported_threshold:
        raise RuntimeError("label leakage: calibration threshold shifted on test perturbation")
    for policy in ("vote", "fixed", "selective"):
        if res_clean[policy] != res_pert[policy]:
            raise RuntimeError(
                f"label leakage: policy {policy!r} changed when test labels were perturbed"
            )
    if res_clean["selective"] != dec_seq:
        raise RuntimeError("selective decisions diverged from benchmark replay")


def _validate_case_sequence(
    test_cases: tuple[Case, ...] | list[Case],
) -> tuple[Case, ...]:
    case_seq = require_sequence(test_cases, "test_cases")
    for item in case_seq:
        if not isinstance(item, Case):
            raise ValueError(
                f"test_cases must contain only Case instances, got {type(item).__name__}"
            )
    return case_seq


def run_vote_only_baseline(
    test_cases: tuple[Case, ...] | list[Case],
    *,
    limit: int = 2,
) -> tuple[Decision, ...]:
    """Fair baseline 1: round-0 independent plurality vote (always 5 calls/case)."""
    case_seq = _validate_case_sequence(test_cases)
    require_int(limit, "limit", minimum=0)
    return tuple(replay(c.trace, "vote", limit) for c in case_seq)


def run_fixed_debate_baseline(
    test_cases: tuple[Case, ...] | list[Case],
    *,
    limit: int = 2,
) -> tuple[Decision, ...]:
    """Fair baseline 2: fixed synchronous debate up to limit (ignores verifier)."""
    case_seq = _validate_case_sequence(test_cases)
    require_int(limit, "limit", minimum=0)
    return tuple(replay(c.trace, "fixed", limit) for c in case_seq)


def run_no_verifier_baseline(
    test_cases: tuple[Case, ...] | list[Case],
    *,
    limit: int = 2,
    threshold: int = 4,
) -> tuple[Decision, ...]:
    """Sanity ablation: selective debate with verifier disabled on every case."""
    case_seq = _validate_case_sequence(test_cases)
    require_int(limit, "limit", minimum=0)
    if type(threshold) is not int or threshold not in THRESHOLDS.values():
        raise ValueError("threshold must be 3, 4, or 5")
    return tuple(
        replay(Trace(c.trace.rounds, False), "selective", limit, threshold)
        for c in case_seq
    )


def run_ungated_selective_baseline(
    test_cases: tuple[Case, ...] | list[Case],
    *,
    limit: int = 2,
    threshold: int = 4,
) -> tuple[Decision, ...]:
    """Controlled test-split ablation forcing verifier=True while holding P fixed at the verifier-calibrated threshold."""
    case_seq = _validate_case_sequence(test_cases)
    require_int(limit, "limit", minimum=0)
    if type(threshold) is not int or threshold not in THRESHOLDS.values():
        raise ValueError("threshold must be 3, 4, or 5")
    return tuple(
        replay(Trace(c.trace.rounds, True), "selective", limit, threshold)
        for c in case_seq
    )


def run_direct_selective_baseline(
    test_cases: tuple[Case, ...] | list[Case],
    *,
    limit: int = 2,
    threshold: int = 4,
) -> tuple[Decision, ...]:
    """Direct test-split selective replay for apples-to-apples latency comparison."""
    case_seq = _validate_case_sequence(test_cases)
    require_int(limit, "limit", minimum=0)
    if type(threshold) is not int or threshold not in THRESHOLDS.values():
        raise ValueError("threshold must be 3, 4, or 5")
    return tuple(replay(c.trace, "selective", limit, threshold) for c in case_seq)


def _require_equal_int(actual: Any, expected: int, label: str) -> None:
    if type(actual) is not int or actual != expected:
        raise RuntimeError(f"{label} mismatch: got {actual!r}, expected {expected!r}")


def _require_equal_bool(actual: Any, expected: bool, label: str) -> None:
    if type(actual) is not bool or actual != expected:
        raise RuntimeError(f"{label} mismatch: got {actual!r}, expected {expected!r}")


def _require_close_float(
    actual: Any,
    expected: float,
    label: str,
    *,
    tol: float = 1e-6,
) -> None:
    if (
        isinstance(expected, bool)
        or not isinstance(expected, (int, float))
        or not math.isfinite(float(expected))
    ):
        raise RuntimeError(f"{label} expected value must be finite, got {expected!r}")
    if (
        isinstance(actual, bool)
        or not isinstance(actual, (int, float))
        or not math.isfinite(float(actual))
        or abs(float(actual) - float(expected)) > tol
    ):
        raise RuntimeError(f"{label} mismatch: got {actual!r}, expected {expected!r}")


def _verify_calibration_table(
    val_cases: tuple[Case, ...],
    reported_calibration: Any,
    expected_selected: int,
    *,
    limit: int,
    label: str,
) -> None:
    if not isinstance(reported_calibration, Mapping):
        raise RuntimeError(f"{label} must be a mapping")
    if set(reported_calibration.keys()) != set(THRESHOLDS.keys()):
        raise RuntimeError(
            f"{label} keys mismatch: got {sorted(reported_calibration.keys())!r}, "
            f"expected {sorted(THRESHOLDS.keys())!r}"
        )
    for rule_name, p_val in THRESHOLDS.items():
        cal_row = reported_calibration.get(rule_name)
        if not isinstance(cal_row, Mapping):
            raise RuntimeError(f"{label}[{rule_name!r}] must be a mapping")
        _require_equal_int(
            cal_row.get("threshold"),
            p_val,
            f"{label}[{rule_name!r}].threshold",
        )
        _require_equal_bool(
            cal_row.get("selected"),
            p_val == expected_selected,
            f"{label}[{rule_name!r}].selected",
        )
        val_p_decs = tuple(
            independent_replay_decision(c.trace, "selective", limit=limit, threshold=p_val)
            for c in val_cases
        )
        verify_policy_score_dict(
            val_cases,
            val_p_decs,
            cal_row,
            "selective",
            limit=limit,
            threshold=p_val,
        )


def _verify_label_leakage_dict(
    reported_leakage: Any,
    expected_cases_checked: int,
    label: str,
) -> None:
    if not isinstance(reported_leakage, Mapping):
        raise RuntimeError(f"{label} must be a mapping")
    _require_equal_bool(reported_leakage.get("verified"), True, f"{label}.verified")
    _require_equal_bool(
        reported_leakage.get("normal_policies_invariant"),
        True,
        f"{label}.normal_policies_invariant",
    )
    _require_equal_bool(
        reported_leakage.get("oracle_rejected_by_replay"),
        True,
        f"{label}.oracle_rejected_by_replay",
    )
    if type(reported_leakage.get("oracle_sensitive_to_truth")) is not bool:
        raise RuntimeError(
            f"{label}.oracle_sensitive_to_truth must be a bool, "
            f"got {reported_leakage.get('oracle_sensitive_to_truth')!r}"
        )
    _require_equal_int(
        reported_leakage.get("perturbed_cases_checked"),
        expected_cases_checked,
        f"{label}.perturbed_cases_checked",
    )


def _verify_reason_counts(
    decisions: tuple[Decision, ...],
    reported_reasons: Any,
    label: str,
) -> None:
    if not isinstance(reported_reasons, Mapping):
        raise RuntimeError(f"{label} must be a mapping")
    expected = {reason: 0 for reason in CANONICAL_REASONS}
    for dec in decisions:
        expected[dec.reason] = expected.get(dec.reason, 0) + 1
    if set(reported_reasons.keys()) != set(expected.keys()):
        raise RuntimeError(
            f"{label} keys mismatch: got {sorted(reported_reasons.keys())!r}, "
            f"expected {sorted(expected.keys())!r}"
        )
    for reason, exp_count in expected.items():
        _require_equal_int(reported_reasons.get(reason), exp_count, f"{label}[{reason!r}]")


def _verify_score_totals_dict(
    reported_score: Any,
    totals: Mapping[str, int],
    label: str,
    *,
    expected_diagnostic_only: bool | None = None,
) -> None:
    if not isinstance(reported_score, Mapping):
        raise RuntimeError(f"{label} must be a mapping")
    for key in ("correct", "total", "corrections", "harmful_flips", "calls"):
        _require_equal_int(reported_score.get(key), totals[key], f"{label}.{key}")
    expected_acc = round(clamp_unit(totals["correct"] / float(totals["total"])), 6)
    _require_close_float(reported_score.get("accuracy"), expected_acc, f"{label}.accuracy")
    if expected_diagnostic_only is not None:
        _require_equal_bool(
            reported_score.get("diagnostic_only"),
            expected_diagnostic_only,
            f"{label}.diagnostic_only",
        )


def _verify_split_all_policies(
    val_cases: tuple[Case, ...],
    test_cases: tuple[Case, ...],
    reported_threshold: Any,
    reported_policies: Any,
    *,
    limit: int,
) -> dict[str, Any]:
    if not isinstance(reported_policies, Mapping):
        raise RuntimeError("reported policies must be a mapping")
    required_policies = (
        "vote",
        "fixed",
        "selective",
        "selective_no_verifier",
        "selective_ungated",
        "oracle-only",
    )
    for pol in required_policies:
        if pol not in reported_policies:
            raise RuntimeError(f"missing required policy {pol!r} in reported policies")

    _, _, raw_results = benchmark(val_cases, test_cases, limit=limit)
    verify_calibration_and_non_leakage(
        val_cases,
        test_cases,
        reported_threshold,
        raw_results["selective"],
        limit=limit,
    )

    vote_decs = run_vote_only_baseline(test_cases, limit=limit)
    fixed_decs = run_fixed_debate_baseline(test_cases, limit=limit)
    no_ver_decs = run_no_verifier_baseline(
        test_cases, limit=limit, threshold=reported_threshold
    )
    ungated_decs = run_ungated_selective_baseline(
        test_cases, limit=limit, threshold=reported_threshold
    )
    disabled_cases = tuple(
        Case(c.key, Trace(tuple(c.trace.rounds), False), c.truth)
        for c in test_cases
    )
    ungated_cases = tuple(
        Case(c.key, Trace(tuple(c.trace.rounds), True), c.truth)
        for c in test_cases
    )

    metrics: dict[str, dict[str, Any]] = {}
    metrics["vote"] = verify_policy_score_dict(
        test_cases, vote_decs, reported_policies["vote"], "vote", limit=limit
    )
    metrics["fixed"] = verify_policy_score_dict(
        test_cases, fixed_decs, reported_policies["fixed"], "fixed", limit=limit
    )
    metrics["selective"] = verify_policy_score_dict(
        test_cases,
        raw_results["selective"],
        reported_policies["selective"],
        "selective",
        limit=limit,
        threshold=reported_threshold,
    )
    metrics["selective_no_verifier"] = verify_policy_score_dict(
        disabled_cases,
        no_ver_decs,
        reported_policies["selective_no_verifier"],
        "selective",
        limit=limit,
        threshold=reported_threshold,
    )
    metrics["selective_ungated"] = verify_policy_score_dict(
        ungated_cases,
        ungated_decs,
        reported_policies["selective_ungated"],
        "selective",
        limit=limit,
        threshold=reported_threshold,
    )
    metrics["oracle-only"] = verify_policy_score_dict(
        test_cases,
        raw_results["oracle-only"],
        reported_policies["oracle-only"],
        "oracle-only",
        limit=limit,
    )

    for pol in required_policies:
        if pol == "oracle-only":
            if "diagnostic_only" not in reported_policies[pol]:
                raise RuntimeError(
                    "policies['oracle-only'] missing required 'diagnostic_only' flag"
                )
            _require_equal_bool(
                reported_policies[pol]["diagnostic_only"],
                True,
                "policies['oracle-only'].diagnostic_only",
            )
        elif "diagnostic_only" in reported_policies[pol]:
            _require_equal_bool(
                reported_policies[pol]["diagnostic_only"],
                False,
                f"policies[{pol!r}].diagnostic_only",
            )

    return {
        "metrics": metrics,
        "decisions": {
            "vote": vote_decs,
            "fixed": fixed_decs,
            "selective": raw_results["selective"],
            "selective_no_verifier": no_ver_decs,
            "selective_ungated": ungated_decs,
            "oracle-only": raw_results["oracle-only"],
        },
    }


def verify_use_case_oracle(
    slug: str,
    result: Mapping[str, Any],
    *,
    seed: int,
    cost_per_call_usd: float = 0.012,
    latency_ms_per_round: float = 420.0,
) -> dict[str, Any]:
    """Run full independent ground-truth oracle verification on a use-case result."""
    require_int(seed, "seed")
    cost_usd = require_float(cost_per_call_usd, "cost_per_call_usd", exclusive_min=0.0)
    round_latency = require_float(
        latency_ms_per_round, "latency_ms_per_round", exclusive_min=0.0
    )
    if slug not in ("clinical_triage_routing", "ci_flaky_triage", "compliance_queue_audit"):
        raise ValueError(f"unknown use-case slug: {slug!r}")
    if not isinstance(result, Mapping):
        raise RuntimeError("result must be a mapping")
    if result.get("slug") != slug:
        raise RuntimeError(
            f"{slug}.slug mismatch: got {result.get('slug')!r}, expected {slug!r}"
        )
    _require_equal_int(result.get("seed"), seed, f"{slug}.seed")

    if slug == "clinical_triage_routing":
        val_enc, test_enc = build_clinical_triage_dataset(seed=seed)
        val_cases = tuple(e.case for e in val_enc)
        test_cases = tuple(e.case for e in test_enc)
        _require_equal_int(result.get("validation_count"), len(val_cases), "clinical.validation_count")
        _require_equal_int(result.get("test_count"), len(test_cases), "clinical.test_count")
        _require_close_float(
            result.get("lab_verified_rate"),
            round(
                safe_ratio(sum(1 for e in test_enc if e.has_lab_panel), len(test_enc)),
                6,
            ),
            "clinical.lab_verified_rate",
        )
        limit = result.get("limit")
        if type(limit) is not int or limit < 0:
            raise RuntimeError(f"clinical.limit invalid: {limit!r}")

        verified = _verify_split_all_policies(
            val_cases,
            test_cases,
            result.get("selected_threshold"),
            result.get("policies"),
            limit=limit,
        )
        m = verified["metrics"]
        decs = verified["decisions"]
        selected_thr = result["selected_threshold"]

        _verify_calibration_table(
            val_cases,
            result.get("calibration"),
            selected_thr,
            limit=limit,
            label="clinical.calibration",
        )
        _verify_reason_counts(decs["selective"], result.get("reason_counts"), "clinical.reason_counts")
        _verify_label_leakage_dict(
            result.get("label_leakage_check"),
            len(test_cases),
            "clinical.label_leakage_check",
        )

        # Independently recompute every row of escalation_ranking and verify values & sort order
        expected_esc_by_id: dict[str, dict[str, Any]] = {}
        expected_flagged = 0
        for enc, dec in zip(test_enc, decs["selective"]):
            _, initial_top_count = independent_plurality(enc.case.trace.rounds[0])
            disagreement = clamp_unit((PANEL - initial_top_count) / float(PANEL - 1))
            acuity_weight = _CLINICAL_ACUITY_SEVERITY.get(dec.answer, 1.0)
            unverified_bonus = 1.5 if dec.reason == "no verifier" else 0.0
            unresolved_bonus = (
                1.2
                if dec.reason in ("round limit", "trace exhausted")
                else 0.3 * float(dec.revisions)
            )
            exp_score = round(
                math.fsum(
                    [
                        acuity_weight * (1.0 + enc.patient_risk_factor),
                        2.5 * disagreement,
                        unverified_bonus,
                        unresolved_bonus,
                    ]
                ),
                6,
            )
            exp_needs_review = (
                dec.reason in ("no verifier", "round limit", "trace exhausted")
                or initial_top_count < selected_thr
                or dec.answer in ("A", "B")
            )
            if exp_needs_review:
                expected_flagged += 1
            expected_esc_by_id[enc.encounter_id] = {
                "encounter_id": enc.encounter_id,
                "symptom_cluster": enc.symptom_cluster,
                "predicted_acuity": dec.answer,
                "patient_risk_factor": round(enc.patient_risk_factor, 4),
                "has_lab_panel": enc.has_lab_panel,
                "escalation_score": exp_score,
                "revisions": dec.revisions,
                "calls": dec.calls,
                "reason": dec.reason,
                "needs_clinician_review": exp_needs_review,
            }

        _require_equal_int(
            result.get("clinician_review_flagged_count"),
            expected_flagged,
            "clinical.clinician_review_flagged_count",
        )

        ranking = result.get("escalation_ranking")
        if not isinstance(ranking, (list, tuple)) or len(ranking) != len(test_enc):
            raise RuntimeError("clinical.escalation_ranking length mismatch")
        seen_ids: list[str] = []
        prev_sort_key: tuple[float, str] | None = None
        for row in ranking:
            if not isinstance(row, Mapping):
                raise RuntimeError("clinical.escalation_ranking row must be a mapping")
            eid = row.get("encounter_id")
            if not isinstance(eid, str) or eid not in expected_esc_by_id:
                raise RuntimeError(f"clinical.escalation_ranking unknown encounter_id: {eid!r}")
            seen_ids.append(eid)
            exp_row = expected_esc_by_id[eid]
            if row.get("symptom_cluster") != exp_row["symptom_cluster"]:
                raise RuntimeError(
                    f"clinical.escalation_ranking[{eid!r}].symptom_cluster mismatch: "
                    f"got {row.get('symptom_cluster')!r}, expected {exp_row['symptom_cluster']!r}"
                )
            if row.get("predicted_acuity") != exp_row["predicted_acuity"]:
                raise RuntimeError(
                    f"clinical.escalation_ranking[{eid!r}].predicted_acuity mismatch: "
                    f"got {row.get('predicted_acuity')!r}, expected {exp_row['predicted_acuity']!r}"
                )
            _require_close_float(
                row.get("patient_risk_factor"),
                exp_row["patient_risk_factor"],
                f"clinical.escalation_ranking[{eid!r}].patient_risk_factor",
                tol=1e-4,
            )
            _require_equal_bool(
                row.get("has_lab_panel"),
                exp_row["has_lab_panel"],
                f"clinical.escalation_ranking[{eid!r}].has_lab_panel",
            )
            _require_close_float(
                row.get("escalation_score"),
                exp_row["escalation_score"],
                f"clinical.escalation_ranking[{eid!r}].escalation_score",
                tol=1e-6,
            )
            _require_equal_int(
                row.get("revisions"),
                exp_row["revisions"],
                f"clinical.escalation_ranking[{eid!r}].revisions",
            )
            _require_equal_int(
                row.get("calls"),
                exp_row["calls"],
                f"clinical.escalation_ranking[{eid!r}].calls",
            )
            if row.get("reason") != exp_row["reason"]:
                raise RuntimeError(
                    f"clinical.escalation_ranking[{eid!r}].reason mismatch: "
                    f"got {row.get('reason')!r}, expected {exp_row['reason']!r}"
                )
            _require_equal_bool(
                row.get("needs_clinician_review"),
                exp_row["needs_clinician_review"],
                f"clinical.escalation_ranking[{eid!r}].needs_clinician_review",
            )
            sort_key = (-float(row["escalation_score"]), eid)
            if prev_sort_key is not None and sort_key < prev_sort_key:
                raise RuntimeError("clinical.escalation_ranking is not sorted by (-score, id)")
            prev_sort_key = sort_key
        if len(set(seen_ids)) != len(expected_esc_by_id) or set(seen_ids) != set(expected_esc_by_id):
            raise RuntimeError("clinical.escalation_ranking encounter IDs have duplicates or omissions")
        expected_order = [
            row["encounter_id"]
            for row in sorted(
                expected_esc_by_id.values(),
                key=lambda r: (-r["escalation_score"], r["encounter_id"]),
            )
        ]
        if seen_ids != expected_order:
            raise RuntimeError("clinical.escalation_ranking ordering diverges from recomputed scores")

        # Verify per-policy cost and latency fields
        for pol in m:
            _require_close_float(
                result["policies"][pol].get("estimated_cost_usd"),
                round(m[pol]["calls"] * cost_usd, 4),
                f"clinical.policies[{pol!r}].estimated_cost_usd",
                tol=1e-4,
            )
            expected_latency = round(
                mean_float([(d.revisions + 1) * round_latency for d in decs[pol]]),
                3,
            )
            _require_close_float(
                result["policies"][pol].get("mean_latency_ms"),
                expected_latency,
                f"clinical.policies[{pol!r}].mean_latency_ms",
                tol=1e-3,
            )

        # Verify every field of operational_impact
        impact = result.get("operational_impact")
        if not isinstance(impact, Mapping):
            raise RuntimeError("clinical.operational_impact must be a mapping")
        calls_saved = m["fixed"]["calls"] - m["selective"]["calls"]
        sel_acc = m["selective"]["correct"] / float(m["selective"]["total"])
        vote_acc = m["vote"]["correct"] / float(m["vote"]["total"])
        fixed_acc = m["fixed"]["correct"] / float(m["fixed"]["total"])
        nv_acc = m["selective_no_verifier"]["correct"] / float(m["selective_no_verifier"]["total"])
        ung_acc = m["selective_ungated"]["correct"] / float(m["selective_ungated"]["total"])
        ora_acc = m["oracle-only"]["correct"] / float(m["oracle-only"]["total"])

        _require_equal_int(impact.get("calls_saved_vs_fixed"), calls_saved, "clinical.impact.calls_saved_vs_fixed")
        _require_close_float(
            impact.get("call_reduction_pct"),
            round(safe_ratio(max(0, calls_saved), m["fixed"]["calls"]) * 100.0, 4),
            "clinical.impact.call_reduction_pct",
            tol=1e-4,
        )
        _require_close_float(
            impact.get("cost_saved_usd_vs_fixed"),
            round(calls_saved * cost_usd, 4),
            "clinical.impact.cost_saved_usd_vs_fixed",
            tol=1e-4,
        )
        _require_equal_int(
            impact.get("harmful_flips_avoided_vs_fixed"),
            m["fixed"]["harmful_flips"] - m["selective"]["harmful_flips"],
            "clinical.impact.harmful_flips_avoided_vs_fixed",
        )
        _require_equal_int(
            impact.get("harmful_flips_avoided_vs_ungated"),
            m["selective_ungated"]["harmful_flips"] - m["selective"]["harmful_flips"],
            "clinical.impact.harmful_flips_avoided_vs_ungated",
        )
        _require_close_float(
            impact.get("accuracy_gain_vs_vote"),
            round(sel_acc - vote_acc, 6),
            "clinical.impact.accuracy_gain_vs_vote",
        )
        _require_close_float(
            impact.get("accuracy_gain_vs_fixed"),
            round(sel_acc - fixed_acc, 6),
            "clinical.impact.accuracy_gain_vs_fixed",
        )
        _require_close_float(
            impact.get("accuracy_gain_vs_no_verifier"),
            round(sel_acc - nv_acc, 6),
            "clinical.impact.accuracy_gain_vs_no_verifier",
        )
        _require_close_float(
            impact.get("accuracy_gain_vs_ungated"),
            round(sel_acc - ung_acc, 6),
            "clinical.impact.accuracy_gain_vs_ungated",
        )
        _require_equal_int(
            impact.get("verifier_gated_count"),
            sum(1 for e in test_enc if not e.has_lab_panel),
            "clinical.impact.verifier_gated_count",
        )
        _require_close_float(
            impact.get("oracle_accuracy_headroom"),
            round(max(0.0, ora_acc - sel_acc), 6),
            "clinical.impact.oracle_accuracy_headroom",
        )
        return {"verified": True, "cases_checked": len(test_cases)}

    if slug == "ci_flaky_triage":
        val_runs, test_runs = build_ci_flaky_dataset(seed=seed)
        val_cases = tuple(r.case for r in val_runs)
        test_cases = tuple(r.case for r in test_runs)
        _require_equal_int(result.get("validation_count"), len(val_cases), "ci.validation_count")
        _require_equal_int(result.get("test_count"), len(test_cases), "ci.test_count")
        _require_equal_int(
            result.get("timed_out_count"),
            sum(1 for r in test_runs if r.timed_out),
            "ci.timed_out_count",
        )
        _verify_label_leakage_dict(
            result.get("label_leakage_check"),
            len(test_cases),
            "ci.label_leakage_check",
        )

        reported_limits = result.get("limits")
        limit_sweep = result.get("limit_sweep")
        default_limit = result.get("default_limit")
        if (
            not isinstance(reported_limits, (list, tuple))
            or not reported_limits
            or not isinstance(limit_sweep, (list, tuple))
            or len(limit_sweep) != len(reported_limits)
        ):
            raise RuntimeError("ci.limit_sweep must match nonempty ci.limits")
        if type(default_limit) is not int or default_limit < 0:
            raise RuntimeError(f"ci.default_limit invalid: {default_limit!r}")

        seen_limits: set[int] = set()
        matched_default_entry: Mapping[str, Any] | None = None
        default_decs: dict[str, tuple[Decision, ...]] | None = None
        for expected_lim, entry in zip(reported_limits, limit_sweep):
            if type(expected_lim) is not int or expected_lim < 0:
                raise RuntimeError(f"ci.limits contains invalid limit: {expected_lim!r}")
            if expected_lim in seen_limits:
                raise RuntimeError(f"ci.limits contains duplicate limit: {expected_lim}")
            seen_limits.add(expected_lim)
            if not isinstance(entry, Mapping):
                raise RuntimeError("ci.limit_sweep entry must be a mapping")
            _require_equal_int(entry.get("limit"), expected_lim, f"ci.limit_sweep[{expected_lim}].limit")

            verified = _verify_split_all_policies(
                val_cases,
                test_cases,
                entry.get("selected_threshold"),
                entry.get("policies"),
                limit=expected_lim,
            )
            m = verified["metrics"]
            decs = verified["decisions"]

            _verify_calibration_table(
                val_cases,
                entry.get("calibration"),
                entry["selected_threshold"],
                limit=expected_lim,
                label=f"ci.limit_sweep[{expected_lim}].calibration",
            )

            for pol in m:
                if "mean_latency_ms" in entry["policies"][pol]:
                    expected_latency = round(
                        mean_float([(d.revisions + 1) * round_latency for d in decs[pol]]),
                        3,
                    )
                    _require_close_float(
                        entry["policies"][pol].get("mean_latency_ms"),
                        expected_latency,
                        f"ci.limit_sweep[{expected_lim}].policies[{pol!r}].mean_latency_ms",
                        tol=1e-3,
                    )

            stopping = entry.get("stopping_reasons")
            if not isinstance(stopping, Mapping):
                raise RuntimeError(f"ci.limit_sweep[{expected_lim}].stopping_reasons must be a mapping")
            for pol in ("vote", "fixed", "selective", "selective_no_verifier", "selective_ungated"):
                _verify_reason_counts(
                    decs[pol],
                    stopping.get(pol),
                    f"ci.limit_sweep[{expected_lim}].stopping_reasons[{pol!r}]",
                )

            calls_saved = m["fixed"]["calls"] - m["selective"]["calls"]
            sel_acc = m["selective"]["correct"] / float(m["selective"]["total"])
            vote_acc = m["vote"]["correct"] / float(m["vote"]["total"])
            fixed_acc = m["fixed"]["correct"] / float(m["fixed"]["total"])
            nv_acc = m["selective_no_verifier"]["correct"] / float(m["selective_no_verifier"]["total"])
            ung_acc = m["selective_ungated"]["correct"] / float(m["selective_ungated"]["total"])
            ora_acc = m["oracle-only"]["correct"] / float(m["oracle-only"]["total"])

            _require_equal_int(
                entry.get("calls_saved_vs_fixed"),
                calls_saved,
                f"ci.limit_sweep[{expected_lim}].calls_saved_vs_fixed",
            )
            _require_close_float(
                entry.get("call_reduction_pct"),
                round(safe_ratio(max(0, calls_saved), m["fixed"]["calls"]) * 100.0, 4),
                f"ci.limit_sweep[{expected_lim}].call_reduction_pct",
                tol=1e-4,
            )
            _require_equal_int(
                entry.get("harmful_flips_avoided_vs_fixed"),
                m["fixed"]["harmful_flips"] - m["selective"]["harmful_flips"],
                f"ci.limit_sweep[{expected_lim}].harmful_flips_avoided_vs_fixed",
            )
            _require_equal_int(
                entry.get("harmful_flips_avoided_vs_ungated"),
                m["selective_ungated"]["harmful_flips"] - m["selective"]["harmful_flips"],
                f"ci.limit_sweep[{expected_lim}].harmful_flips_avoided_vs_ungated",
            )
            _require_close_float(
                entry.get("accuracy_gain_vs_vote"),
                round(sel_acc - vote_acc, 6),
                f"ci.limit_sweep[{expected_lim}].accuracy_gain_vs_vote",
            )
            _require_close_float(
                entry.get("accuracy_gain_vs_fixed"),
                round(sel_acc - fixed_acc, 6),
                f"ci.limit_sweep[{expected_lim}].accuracy_gain_vs_fixed",
            )
            _require_close_float(
                entry.get("accuracy_gain_vs_no_verifier"),
                round(sel_acc - nv_acc, 6),
                f"ci.limit_sweep[{expected_lim}].accuracy_gain_vs_no_verifier",
            )
            _require_close_float(
                entry.get("accuracy_gain_vs_ungated"),
                round(sel_acc - ung_acc, 6),
                f"ci.limit_sweep[{expected_lim}].accuracy_gain_vs_ungated",
            )
            _require_close_float(
                entry.get("oracle_accuracy_headroom"),
                round(max(0.0, ora_acc - sel_acc), 6),
                f"ci.limit_sweep[{expected_lim}].oracle_accuracy_headroom",
            )
            if expected_lim == default_limit:
                matched_default_entry = entry
                default_decs = decs

        if matched_default_entry is None or default_decs is None:
            raise RuntimeError(f"ci.default_limit ({default_limit}) missing from limit_sweep")
        default_summary = result.get("default_summary")
        if not isinstance(default_summary, Mapping) or dict(default_summary) != dict(matched_default_entry):
            raise RuntimeError("ci.default_summary diverges from verified limit_sweep default entry")

        # Independently recompute run_exposure_ranking and category_risk_ranking at default_limit
        expected_runs_by_id: dict[str, dict[str, Any]] = {}
        by_category: dict[str, list[tuple[Any, Decision, Decision]]] = {}
        for run, fixed_dec, sel_dec in zip(
            test_runs, default_decs["fixed"], default_decs["selective"]
        ):
            by_category.setdefault(run.category, []).append((run, fixed_dec, sel_dec))
            initial_correct = independent_plurality(run.case.trace.rounds[0])[0] == run.case.truth
            fixed_harmful = initial_correct and (fixed_dec.answer != run.case.truth)
            selective_harmful = initial_correct and (sel_dec.answer != run.case.truth)
            exp_run_exposure = round(
                math.fsum(
                    [
                        float(run.pipeline_criticality),
                        3.0 if fixed_harmful else 0.0,
                        1.5 if sel_dec.reason == "no verifier" else 0.0,
                        1.2 if sel_dec.reason == "trace exhausted" else 0.0,
                        0.8 if sel_dec.reason == "round limit" else 0.0,
                    ]
                ),
                6,
            )
            expected_runs_by_id[run.run_id] = {
                "run_id": run.run_id,
                "category": run.category,
                "pipeline_criticality": round(run.pipeline_criticality, 4),
                "timed_out": run.timed_out,
                "verifier": run.case.trace.verifier,
                "selective_answer": sel_dec.answer,
                "selective_reason": sel_dec.reason,
                "selective_calls": sel_dec.calls,
                "fixed_calls": fixed_dec.calls,
                "fixed_harmful_flip": fixed_harmful,
                "selective_harmful_flip": selective_harmful,
                "run_exposure": exp_run_exposure,
            }

        run_rows = result.get("run_exposure_ranking")
        if not isinstance(run_rows, (list, tuple)) or len(run_rows) != len(expected_runs_by_id):
            raise RuntimeError("ci.run_exposure_ranking length mismatch")
        seen_run_ids: list[str] = []
        prev_run_key: tuple[float, str] | None = None
        for row in run_rows:
            if not isinstance(row, Mapping):
                raise RuntimeError("ci.run_exposure_ranking row must be a mapping")
            rid = row.get("run_id")
            if not isinstance(rid, str) or rid not in expected_runs_by_id:
                raise RuntimeError(f"ci.run_exposure_ranking unknown run_id: {rid!r}")
            seen_run_ids.append(rid)
            exp_row = expected_runs_by_id[rid]
            if row.get("category") != exp_row["category"]:
                raise RuntimeError(
                    f"ci.run_exposure_ranking[{rid!r}].category mismatch: "
                    f"got {row.get('category')!r}, expected {exp_row['category']!r}"
                )
            _require_close_float(
                row.get("pipeline_criticality"),
                exp_row["pipeline_criticality"],
                f"ci.run_exposure_ranking[{rid!r}].pipeline_criticality",
                tol=1e-4,
            )
            _require_equal_bool(
                row.get("timed_out"),
                exp_row["timed_out"],
                f"ci.run_exposure_ranking[{rid!r}].timed_out",
            )
            _require_equal_bool(
                row.get("verifier"),
                exp_row["verifier"],
                f"ci.run_exposure_ranking[{rid!r}].verifier",
            )
            if row.get("selective_answer") != exp_row["selective_answer"]:
                raise RuntimeError(
                    f"ci.run_exposure_ranking[{rid!r}].selective_answer mismatch: "
                    f"got {row.get('selective_answer')!r}, expected {exp_row['selective_answer']!r}"
                )
            if row.get("selective_reason") != exp_row["selective_reason"]:
                raise RuntimeError(
                    f"ci.run_exposure_ranking[{rid!r}].selective_reason mismatch: "
                    f"got {row.get('selective_reason')!r}, expected {exp_row['selective_reason']!r}"
                )
            _require_equal_int(
                row.get("selective_calls"),
                exp_row["selective_calls"],
                f"ci.run_exposure_ranking[{rid!r}].selective_calls",
            )
            _require_equal_int(
                row.get("fixed_calls"),
                exp_row["fixed_calls"],
                f"ci.run_exposure_ranking[{rid!r}].fixed_calls",
            )
            _require_equal_bool(
                row.get("fixed_harmful_flip"),
                exp_row["fixed_harmful_flip"],
                f"ci.run_exposure_ranking[{rid!r}].fixed_harmful_flip",
            )
            _require_equal_bool(
                row.get("selective_harmful_flip"),
                exp_row["selective_harmful_flip"],
                f"ci.run_exposure_ranking[{rid!r}].selective_harmful_flip",
            )
            _require_close_float(
                row.get("run_exposure"),
                exp_row["run_exposure"],
                f"ci.run_exposure_ranking[{rid!r}].run_exposure",
                tol=1e-6,
            )
            run_sort_key = (-float(row["run_exposure"]), rid)
            if prev_run_key is not None and run_sort_key < prev_run_key:
                raise RuntimeError("ci.run_exposure_ranking is not sorted by (-run_exposure, run_id)")
            prev_run_key = run_sort_key
        if len(set(seen_run_ids)) != len(expected_runs_by_id) or set(seen_run_ids) != set(expected_runs_by_id):
            raise RuntimeError("ci.run_exposure_ranking run IDs have duplicates or omissions")
        expected_run_order = [
            row["run_id"]
            for row in sorted(
                expected_runs_by_id.values(),
                key=lambda r: (-r["run_exposure"], r["run_id"]),
            )
        ]
        if seen_run_ids != expected_run_order:
            raise RuntimeError("ci.run_exposure_ranking ordering diverges from recomputed scores")

        expected_cats_by_name: dict[str, dict[str, Any]] = {}
        for category, items in by_category.items():
            count = len(items)
            fixed_flips = 0
            selective_flips = 0
            timeouts = 0
            unverified = 0
            criticalities: list[float] = []
            for run, fixed_dec, sel_dec in items:
                init_ok = independent_plurality(run.case.trace.rounds[0])[0] == run.case.truth
                if init_ok and fixed_dec.answer != run.case.truth:
                    fixed_flips += 1
                if init_ok and sel_dec.answer != run.case.truth:
                    selective_flips += 1
                if sel_dec.reason == "trace exhausted":
                    timeouts += 1
                if not run.case.trace.verifier:
                    unverified += 1
                criticalities.append(run.pipeline_criticality)
            raw_mean_crit = mean_float(criticalities)
            fixed_flip_rate = safe_ratio(fixed_flips, count)
            unverified_rate = safe_ratio(unverified, count)
            timeout_rate = safe_ratio(timeouts, count)
            flips_shielded = fixed_flips - selective_flips
            exp_cat_exposure = round(
                math.fsum(
                    [
                        raw_mean_crit * (1.0 + 4.0 * fixed_flip_rate),
                        2.0 * unverified_rate,
                        1.5 * timeout_rate,
                        0.5 * float(max(0, flips_shielded)),
                    ]
                ),
                6,
            )
            expected_cats_by_name[category] = {
                "category": category,
                "run_count": count,
                "mean_criticality": round(raw_mean_crit, 6),
                "fixed_harmful_flips": fixed_flips,
                "selective_harmful_flips": selective_flips,
                "flips_shielded": flips_shielded,
                "trace_exhausted_count": timeouts,
                "unverified_count": unverified,
                "harmful_flip_exposure": exp_cat_exposure,
            }

        cat_rows = result.get("category_risk_ranking")
        if not isinstance(cat_rows, (list, tuple)) or len(cat_rows) != len(expected_cats_by_name):
            raise RuntimeError("ci.category_risk_ranking length mismatch")
        seen_cats: list[str] = []
        prev_cat_key: tuple[float, str] | None = None
        for row in cat_rows:
            if not isinstance(row, Mapping):
                raise RuntimeError("ci.category_risk_ranking row must be a mapping")
            cat = row.get("category")
            if not isinstance(cat, str) or cat not in expected_cats_by_name:
                raise RuntimeError(f"ci.category_risk_ranking unknown category: {cat!r}")
            seen_cats.append(cat)
            exp_row = expected_cats_by_name[cat]
            _require_equal_int(
                row.get("run_count"),
                exp_row["run_count"],
                f"ci.category_risk_ranking[{cat!r}].run_count",
            )
            _require_close_float(
                row.get("mean_criticality"),
                exp_row["mean_criticality"],
                f"ci.category_risk_ranking[{cat!r}].mean_criticality",
                tol=1e-6,
            )
            _require_equal_int(
                row.get("fixed_harmful_flips"),
                exp_row["fixed_harmful_flips"],
                f"ci.category_risk_ranking[{cat!r}].fixed_harmful_flips",
            )
            _require_equal_int(
                row.get("selective_harmful_flips"),
                exp_row["selective_harmful_flips"],
                f"ci.category_risk_ranking[{cat!r}].selective_harmful_flips",
            )
            _require_equal_int(
                row.get("flips_shielded"),
                exp_row["flips_shielded"],
                f"ci.category_risk_ranking[{cat!r}].flips_shielded",
            )
            _require_equal_int(
                row.get("trace_exhausted_count"),
                exp_row["trace_exhausted_count"],
                f"ci.category_risk_ranking[{cat!r}].trace_exhausted_count",
            )
            _require_equal_int(
                row.get("unverified_count"),
                exp_row["unverified_count"],
                f"ci.category_risk_ranking[{cat!r}].unverified_count",
            )
            _require_close_float(
                row.get("harmful_flip_exposure"),
                exp_row["harmful_flip_exposure"],
                f"ci.category_risk_ranking[{cat!r}].harmful_flip_exposure",
                tol=1e-6,
            )
            cat_sort_key = (-float(row["harmful_flip_exposure"]), cat)
            if prev_cat_key is not None and cat_sort_key < prev_cat_key:
                raise RuntimeError(
                    "ci.category_risk_ranking is not sorted by (-harmful_flip_exposure, category)"
                )
            prev_cat_key = cat_sort_key
        if len(set(seen_cats)) != len(expected_cats_by_name) or set(seen_cats) != set(expected_cats_by_name):
            raise RuntimeError("ci.category_risk_ranking categories have duplicates or omissions")
        expected_cat_order = [
            row["category"]
            for row in sorted(
                expected_cats_by_name.values(),
                key=lambda r: (-r["harmful_flip_exposure"], r["category"]),
            )
        ]
        if seen_cats != expected_cat_order:
            raise RuntimeError("ci.category_risk_ranking ordering diverges from recomputed scores")

        return {"verified": True, "cases_checked": len(test_cases)}

    if slug == "compliance_queue_audit":
        queues = build_compliance_queues(seed=seed)
        by_id = {q.queue_id: q for q in queues}
        _require_equal_int(result.get("queue_count"), len(queues), "compliance.queue_count")
        if "label_leakage_check" in result:
            _verify_label_leakage_dict(
                result.get("label_leakage_check"),
                sum(len(q.test) for q in queues),
                "compliance.label_leakage_check",
            )

        rows = result.get("queue_governance_ranking")
        if not isinstance(rows, (list, tuple)) or len(rows) != len(by_id):
            raise RuntimeError(
                f"compliance.queue_governance_ranking length mismatch: "
                f"got {len(rows) if isinstance(rows, (list, tuple)) else type(rows).__name__}, "
                f"expected {len(by_id)}"
            )
        seen_ids: list[str] = []
        for row in rows:
            if not isinstance(row, Mapping):
                raise RuntimeError("compliance queue row must be a mapping")
            qid = row.get("queue_id")
            if not isinstance(qid, str) or qid not in by_id:
                raise RuntimeError(f"compliance unknown queue_id: {qid!r}")
            seen_ids.append(qid)
        if len(set(seen_ids)) != len(by_id) or set(seen_ids) != set(by_id):
            raise RuntimeError(
                f"compliance queue_id set mismatch (duplicates or omissions): {seen_ids!r}"
            )

        all_pol_names = (
            "vote",
            "fixed",
            "selective",
            "selective_no_verifier",
            "selective_ungated",
            "oracle-only",
        )
        gt_pooled: dict[str, dict[str, int]] = {
            pol: {
                "correct": 0,
                "total": 0,
                "corrections": 0,
                "harmful_flips": 0,
                "calls": 0,
            }
            for pol in all_pol_names
        }
        gt_sel_within_budget = 0
        gt_fix_within_budget = 0
        gt_sel_meeting_sla = 0
        total_checked = 0
        expected_priorities: dict[str, float] = {}
        prev_queue_key: tuple[float, str] | None = None

        for row in rows:
            qid = row["queue_id"]
            q = by_id[qid]
            _require_equal_int(row.get("limit"), q.limit, f"compliance[{qid}].limit")
            _require_equal_int(row.get("max_calls"), q.max_calls, f"compliance[{qid}].max_calls")
            _require_equal_int(
                row.get("validation_count"), len(q.validation), f"compliance[{qid}].validation_count"
            )
            _require_equal_int(row.get("test_count"), len(q.test), f"compliance[{qid}].test_count")
            _require_close_float(
                row.get("verifier_coverage"),
                round(safe_ratio(sum(1 for c in q.test if c.trace.verifier), len(q.test)), 6),
                f"compliance[{qid}].verifier_coverage",
            )
            _require_close_float(
                row.get("min_accuracy"),
                round(q.min_accuracy, 6),
                f"compliance[{qid}].min_accuracy",
            )
            _require_close_float(
                row.get("materiality_weight"),
                round(q.materiality_weight, 4),
                f"compliance[{qid}].materiality_weight",
                tol=1e-4,
            )

            verified = _verify_split_all_policies(
                q.validation,
                q.test,
                row.get("selected_threshold"),
                row.get("policies"),
                limit=q.limit,
            )
            m = verified["metrics"]
            decs = verified["decisions"]

            _verify_reason_counts(
                decs["selective"],
                row.get("reason_counts"),
                f"compliance[{qid}].reason_counts",
            )
            _verify_label_leakage_dict(
                row.get("label_leakage_check"),
                len(q.test),
                f"compliance[{qid}].label_leakage_check",
            )
            if "calibration" in row:
                _verify_calibration_table(
                    q.validation,
                    row.get("calibration"),
                    row["selected_threshold"],
                    limit=q.limit,
                    label=f"compliance[{qid}].calibration",
                )

            # Verify within_budget and meets_sla for every policy on this queue
            for pol in all_pol_names:
                pol_acc = m[pol]["correct"] / float(m[pol]["total"])
                _require_equal_bool(
                    row["policies"][pol].get("within_budget"),
                    m[pol]["calls"] <= q.max_calls,
                    f"compliance[{qid}].policies[{pol!r}].within_budget",
                )
                _require_equal_bool(
                    row["policies"][pol].get("meets_sla"),
                    pol_acc >= q.min_accuracy,
                    f"compliance[{qid}].policies[{pol!r}].meets_sla",
                )
                for field in ("correct", "total", "corrections", "harmful_flips", "calls"):
                    gt_pooled[pol][field] += m[pol][field]

            if m["selective"]["calls"] <= q.max_calls:
                gt_sel_within_budget += 1
            if m["fixed"]["calls"] <= q.max_calls:
                gt_fix_within_budget += 1
            if (m["selective"]["correct"] / float(m["selective"]["total"])) >= q.min_accuracy:
                gt_sel_meeting_sla += 1

            # Verify threshold_comparison for P=3, 4, 5
            tc_map = row.get("threshold_comparison")
            if not isinstance(tc_map, Mapping) or set(tc_map.keys()) != set(THRESHOLDS.keys()):
                raise RuntimeError(f"compliance[{qid}].threshold_comparison keys invalid")
            for rule_name, p_val in THRESHOLDS.items():
                tc_row = tc_map.get(rule_name)
                if not isinstance(tc_row, Mapping):
                    raise RuntimeError(
                        f"compliance[{qid}].threshold_comparison[{rule_name!r}] must be a mapping"
                    )
                _require_equal_int(
                    tc_row.get("threshold"),
                    p_val,
                    f"compliance[{qid}].threshold_comparison[{rule_name!r}].threshold",
                )
                _require_equal_bool(
                    tc_row.get("calibrated_selected"),
                    p_val == row["selected_threshold"],
                    f"compliance[{qid}].threshold_comparison[{rule_name!r}].calibrated_selected",
                )
                val_p_decs = tuple(
                    independent_replay_decision(c.trace, "selective", limit=q.limit, threshold=p_val)
                    for c in q.validation
                )
                test_p_decs = tuple(
                    independent_replay_decision(c.trace, "selective", limit=q.limit, threshold=p_val)
                    for c in q.test
                )
                verify_policy_score_dict(
                    q.validation,
                    val_p_decs,
                    tc_row.get("validation"),
                    "selective",
                    limit=q.limit,
                    threshold=p_val,
                )
                test_p_m = verify_policy_score_dict(
                    q.test,
                    test_p_decs,
                    tc_row.get("test"),
                    "selective",
                    limit=q.limit,
                    threshold=p_val,
                )
                test_p_acc = test_p_m["correct"] / float(test_p_m["total"])
                _require_equal_bool(
                    tc_row.get("within_budget"),
                    test_p_m["calls"] <= q.max_calls,
                    f"compliance[{qid}].threshold_comparison[{rule_name!r}].within_budget",
                )
                _require_equal_bool(
                    tc_row.get("meets_sla"),
                    test_p_acc >= q.min_accuracy,
                    f"compliance[{qid}].threshold_comparison[{rule_name!r}].meets_sla",
                )

            # Verify per-queue derived impact fields
            q_calls_saved = m["fixed"]["calls"] - m["selective"]["calls"]
            _require_equal_int(
                row.get("calls_saved_vs_fixed"),
                q_calls_saved,
                f"compliance[{qid}].calls_saved_vs_fixed",
            )
            _require_close_float(
                row.get("call_reduction_pct"),
                round(safe_ratio(max(0, q_calls_saved), m["fixed"]["calls"]) * 100.0, 4),
                f"compliance[{qid}].call_reduction_pct",
                tol=1e-4,
            )
            _require_equal_int(
                row.get("harmful_flips_avoided_vs_fixed"),
                m["fixed"]["harmful_flips"] - m["selective"]["harmful_flips"],
                f"compliance[{qid}].harmful_flips_avoided_vs_fixed",
            )
            _require_close_float(
                row.get("budget_utilization_selective"),
                round(m["selective"]["calls"] / float(q.max_calls), 6),
                f"compliance[{qid}].budget_utilization_selective",
            )

            # Independently recompute governance_priority and verify descending order
            q_sel_acc = m["selective"]["correct"] / float(m["selective"]["total"])
            q_fix_acc = m["fixed"]["correct"] / float(m["fixed"]["total"])
            q_vote_acc = m["vote"]["correct"] / float(m["vote"]["total"])
            net_acc_gain = max(0.0, q_sel_acc - q_fix_acc, q_sel_acc - q_vote_acc)
            call_sav_ratio = safe_ratio(max(0, q_calls_saved), m["fixed"]["calls"])
            flips_saved = max(0, m["fixed"]["harmful_flips"] - m["selective"]["harmful_flips"])
            flip_avoid_rate = clamp_unit(flips_saved / float(m["selective"]["total"]))
            sla_gap = max(0.0, q.min_accuracy - q_sel_acc)
            budget_overrun = max(0.0, (m["selective"]["calls"] - q.max_calls) / float(q.max_calls))
            exp_priority = round(
                math.fsum(
                    [
                        float(q.materiality_weight)
                        * (
                            1.0
                            + 3.0 * net_acc_gain
                            + 2.0 * call_sav_ratio
                            + 2.5 * flip_avoid_rate
                        ),
                        4.0 * sla_gap,
                        3.0 * budget_overrun,
                    ]
                ),
                6,
            )
            expected_priorities[qid] = exp_priority
            _require_close_float(
                row.get("governance_priority"),
                exp_priority,
                f"compliance[{qid}].governance_priority",
                tol=1e-6,
            )
            queue_sort_key = (-float(row["governance_priority"]), qid)
            if prev_queue_key is not None and queue_sort_key < prev_queue_key:
                raise RuntimeError(
                    "compliance.queue_governance_ranking is not sorted by (-governance_priority, queue_id)"
                )
            prev_queue_key = queue_sort_key
            total_checked += len(q.test)

        expected_queue_order = sorted(
            expected_priorities.keys(),
            key=lambda qid: (-expected_priorities[qid], qid),
        )
        if seen_ids != expected_queue_order:
            raise RuntimeError(
                "compliance.queue_governance_ranking ordering diverges from recomputed priorities"
            )

        _require_equal_int(result.get("total_test_cases"), total_checked, "compliance.total_test_cases")

        # Independently verify pooled portfolio_policies
        port_policies = result.get("portfolio_policies")
        if not isinstance(port_policies, Mapping):
            raise RuntimeError("compliance.portfolio_policies must be a mapping")
        for pol in all_pol_names:
            _verify_score_totals_dict(
                port_policies.get(pol),
                gt_pooled[pol],
                f"compliance.portfolio_policies[{pol!r}]",
                expected_diagnostic_only=(pol == "oracle-only"),
            )

        # Independently verify every field of portfolio_impact
        port_impact = result.get("portfolio_impact")
        if not isinstance(port_impact, Mapping):
            raise RuntimeError("compliance.portfolio_impact must be a mapping")
        total_calls_saved = gt_pooled["fixed"]["calls"] - gt_pooled["selective"]["calls"]
        sel_acc = clamp_unit(gt_pooled["selective"]["correct"] / float(gt_pooled["selective"]["total"]))
        vote_acc = clamp_unit(gt_pooled["vote"]["correct"] / float(gt_pooled["vote"]["total"]))
        fixed_acc = clamp_unit(gt_pooled["fixed"]["correct"] / float(gt_pooled["fixed"]["total"]))
        nv_acc = clamp_unit(
            gt_pooled["selective_no_verifier"]["correct"]
            / float(gt_pooled["selective_no_verifier"]["total"])
        )
        ung_acc = clamp_unit(
            gt_pooled["selective_ungated"]["correct"]
            / float(gt_pooled["selective_ungated"]["total"])
        )
        ora_acc = clamp_unit(gt_pooled["oracle-only"]["correct"] / float(gt_pooled["oracle-only"]["total"]))

        _require_equal_int(
            port_impact.get("total_calls_saved_vs_fixed"),
            total_calls_saved,
            "compliance.portfolio_impact.total_calls_saved_vs_fixed",
        )
        _require_close_float(
            port_impact.get("call_reduction_pct"),
            round(safe_ratio(max(0, total_calls_saved), gt_pooled["fixed"]["calls"]) * 100.0, 4),
            "compliance.portfolio_impact.call_reduction_pct",
            tol=1e-4,
        )
        _require_equal_int(
            port_impact.get("total_harmful_flips_avoided_vs_fixed"),
            gt_pooled["fixed"]["harmful_flips"] - gt_pooled["selective"]["harmful_flips"],
            "compliance.portfolio_impact.total_harmful_flips_avoided_vs_fixed",
        )
        _require_equal_int(
            port_impact.get("total_harmful_flips_avoided_vs_ungated"),
            gt_pooled["selective_ungated"]["harmful_flips"] - gt_pooled["selective"]["harmful_flips"],
            "compliance.portfolio_impact.total_harmful_flips_avoided_vs_ungated",
        )
        _require_close_float(
            port_impact.get("accuracy_gain_vs_vote"),
            round(sel_acc - vote_acc, 6),
            "compliance.portfolio_impact.accuracy_gain_vs_vote",
        )
        _require_close_float(
            port_impact.get("accuracy_gain_vs_fixed"),
            round(sel_acc - fixed_acc, 6),
            "compliance.portfolio_impact.accuracy_gain_vs_fixed",
        )
        _require_close_float(
            port_impact.get("accuracy_gain_vs_no_verifier"),
            round(sel_acc - nv_acc, 6),
            "compliance.portfolio_impact.accuracy_gain_vs_no_verifier",
        )
        _require_close_float(
            port_impact.get("accuracy_gain_vs_ungated"),
            round(sel_acc - ung_acc, 6),
            "compliance.portfolio_impact.accuracy_gain_vs_ungated",
        )
        _require_close_float(
            port_impact.get("oracle_accuracy_headroom"),
            round(max(0.0, ora_acc - sel_acc), 6),
            "compliance.portfolio_impact.oracle_accuracy_headroom",
        )
        _require_equal_int(
            port_impact.get("queues_selective_within_budget"),
            gt_sel_within_budget,
            "compliance.portfolio_impact.queues_selective_within_budget",
        )
        _require_equal_int(
            port_impact.get("queues_fixed_within_budget"),
            gt_fix_within_budget,
            "compliance.portfolio_impact.queues_fixed_within_budget",
        )
        _require_equal_int(
            port_impact.get("queues_selective_meeting_sla"),
            gt_sel_meeting_sla,
            "compliance.portfolio_impact.queues_selective_meeting_sla",
        )
        _require_equal_bool(
            port_impact.get("all_queues_non_leakage_verified"),
            True,
            "compliance.portfolio_impact.all_queues_non_leakage_verified",
        )
        return {"verified": True, "cases_checked": total_checked}

    raise ValueError(f"unknown use-case slug: {slug!r}")


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Deterministic linear-interpolation percentile on a nonempty sorted list."""
    if not sorted_values:
        raise ValueError("sorted_values must be nonempty")
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    lower = int(math.floor(rank))
    upper = int(math.ceil(rank))
    if lower == upper:
        return sorted_values[lower]
    weight = rank - lower
    return sorted_values[lower] + weight * (sorted_values[upper] - sorted_values[lower])


def _measure_memory_bytes(fn: Callable[[], Any]) -> tuple[Any, int]:
    """Measure workload allocation in bytes without disturbing caller tracemalloc.

    When tracemalloc is inactive, starts tracing cleanly and measures true
    transient peak memory, stopping before return. When the caller already has
    tracemalloc active, never calls reset_peak() or stop() so the caller's peak
    watermark is preserved, and measures retained snapshot allocation deltas.
    """
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            result = fn()
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        return result, max(1, int(peak))

    # Caller already started tracemalloc: never call reset_peak() or stop().
    ignore_filters = (tracemalloc.Filter(False, tracemalloc.__file__),)
    snap_before = tracemalloc.take_snapshot().filter_traces(ignore_filters)
    cur_before, _ = tracemalloc.get_traced_memory()
    result = fn()
    cur_after, _ = tracemalloc.get_traced_memory()
    snap_after = tracemalloc.take_snapshot().filter_traces(ignore_filters)
    diff = snap_after.compare_to(snap_before, "lineno")
    positive_diff = sum(stat.size_diff for stat in diff if stat.size_diff > 0)
    current_delta = max(0, cur_after - cur_before)
    measured = max(positive_diff, current_delta)
    return result, max(1, int(measured))


def _time_callable(fn: Callable[[], Any], runs: int) -> tuple[Any, dict[str, float]]:
    """Measure real wall-clock latency distribution and memory footprint."""
    require_int(runs, "runs", minimum=1)
    # One warm-up + memory measurement pass
    sample_result, peak_bytes = _measure_memory_bytes(fn)

    timings_ms: list[float] = []
    last_result = sample_result
    for _ in range(runs):
        t0 = time.perf_counter()
        last_result = fn()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        timings_ms.append(max(elapsed_ms, 1e-6))

    sorted_ms = sorted(timings_ms)
    mean_ms = math.fsum(sorted_ms) / len(sorted_ms)
    p50_ms = _percentile(sorted_ms, 50.0)
    p95_ms = max(p50_ms, _percentile(sorted_ms, 95.0))
    ops_per_sec = 1000.0 / mean_ms
    peak_memory_kb = max(1e-3, peak_bytes / 1024.0)

    return last_result, {
        "mean_ms": round(mean_ms, 4),
        "p50_ms": round(p50_ms, 4),
        "p95_ms": round(p95_ms, 4),
        "ops_per_sec": round(ops_per_sec, 2),
        "peak_memory_kb": round(peak_memory_kb, 3),
    }


def _benchmark_baselines(
    test_cases: tuple[Case, ...],
    *,
    limit: int,
    threshold: int,
    runs: int,
) -> dict[str, dict[str, float]]:
    # Pre-construct verifier-disabled and ungated traces outside the timed loop
    # so all direct replay baselines measure pure policy replay without extra
    # Trace.__post_init__ re-validation overhead.
    disabled_cases = tuple(
        Case(c.key, Trace(tuple(c.trace.rounds), False), c.truth)
        for c in test_cases
    )
    ungated_cases = tuple(
        Case(c.key, Trace(tuple(c.trace.rounds), True), c.truth)
        for c in test_cases
    )
    _, vote_stats = _time_callable(
        lambda: run_vote_only_baseline(test_cases, limit=limit), runs
    )
    _, fixed_stats = _time_callable(
        lambda: run_fixed_debate_baseline(test_cases, limit=limit), runs
    )
    _, sel_direct_stats = _time_callable(
        lambda: run_direct_selective_baseline(test_cases, limit=limit, threshold=threshold),
        runs,
    )
    _, no_ver_stats = _time_callable(
        lambda: run_direct_selective_baseline(
            disabled_cases, limit=limit, threshold=threshold
        ),
        runs,
    )
    _, ungated_stats = _time_callable(
        lambda: run_direct_selective_baseline(
            ungated_cases, limit=limit, threshold=threshold
        ),
        runs,
    )
    return {
        "vote_only": {
            "mean_ms": vote_stats["mean_ms"],
            "peak_memory_kb": vote_stats["peak_memory_kb"],
        },
        "fixed_debate": {
            "mean_ms": fixed_stats["mean_ms"],
            "peak_memory_kb": fixed_stats["peak_memory_kb"],
        },
        "selective_direct": {
            "mean_ms": sel_direct_stats["mean_ms"],
            "peak_memory_kb": sel_direct_stats["peak_memory_kb"],
        },
        "selective_no_verifier": {
            "mean_ms": no_ver_stats["mean_ms"],
            "peak_memory_kb": no_ver_stats["peak_memory_kb"],
        },
        "selective_ungated": {
            "mean_ms": ungated_stats["mean_ms"],
            "peak_memory_kb": ungated_stats["peak_memory_kb"],
        },
    }


def _benchmark_multi_queue_baselines(
    queues: tuple[ComplianceQueueSpec, ...],
    selected_by_queue: Mapping[str, int],
    *,
    runs: int,
) -> dict[str, dict[str, float]]:
    # Pre-construct per-queue test bundles using each queue's own limit and
    # calibrated threshold outside the timed replay loops.
    per_queue = tuple(
        (q.test, q.limit, selected_by_queue[q.queue_id]) for q in queues
    )
    per_queue_disabled = tuple(
        (
            tuple(
                Case(c.key, Trace(tuple(c.trace.rounds), False), c.truth)
                for c in q.test
            ),
            q.limit,
            selected_by_queue[q.queue_id],
        )
        for q in queues
    )
    per_queue_ungated = tuple(
        (
            tuple(
                Case(c.key, Trace(tuple(c.trace.rounds), True), c.truth)
                for c in q.test
            ),
            q.limit,
            selected_by_queue[q.queue_id],
        )
        for q in queues
    )

    _, vote_stats = _time_callable(
        lambda: tuple(
            d for cases, lim, _ in per_queue for d in run_vote_only_baseline(cases, limit=lim)
        ),
        runs,
    )
    _, fixed_stats = _time_callable(
        lambda: tuple(
            d for cases, lim, _ in per_queue for d in run_fixed_debate_baseline(cases, limit=lim)
        ),
        runs,
    )
    _, sel_direct_stats = _time_callable(
        lambda: tuple(
            d
            for cases, lim, thr in per_queue
            for d in run_direct_selective_baseline(cases, limit=lim, threshold=thr)
        ),
        runs,
    )
    _, no_ver_stats = _time_callable(
        lambda: tuple(
            d
            for cases, lim, thr in per_queue_disabled
            for d in run_direct_selective_baseline(cases, limit=lim, threshold=thr)
        ),
        runs,
    )
    _, ungated_stats = _time_callable(
        lambda: tuple(
            d
            for cases, lim, thr in per_queue_ungated
            for d in run_direct_selective_baseline(cases, limit=lim, threshold=thr)
        ),
        runs,
    )
    return {
        "vote_only": {
            "mean_ms": vote_stats["mean_ms"],
            "peak_memory_kb": vote_stats["peak_memory_kb"],
        },
        "fixed_debate": {
            "mean_ms": fixed_stats["mean_ms"],
            "peak_memory_kb": fixed_stats["peak_memory_kb"],
        },
        "selective_direct": {
            "mean_ms": sel_direct_stats["mean_ms"],
            "peak_memory_kb": sel_direct_stats["peak_memory_kb"],
        },
        "selective_no_verifier": {
            "mean_ms": no_ver_stats["mean_ms"],
            "peak_memory_kb": no_ver_stats["peak_memory_kb"],
        },
        "selective_ungated": {
            "mean_ms": ungated_stats["mean_ms"],
            "peak_memory_kb": ungated_stats["peak_memory_kb"],
        },
    }


def _benchmark_clinical(runs: int, seed: int) -> dict[str, Any]:
    val_enc, test_enc = build_clinical_triage_dataset(seed=seed)
    test_cases = tuple(e.case for e in test_enc)

    result, stats = _time_callable(
        lambda: run_clinical_triage_routing(val_enc, test_enc, seed=seed),
        runs,
    )
    oracle_check = verify_use_case_oracle("clinical_triage_routing", result, seed=seed)
    baselines = _benchmark_baselines(
        test_cases,
        limit=result["limit"],
        threshold=result["selected_threshold"],
        runs=runs,
    )

    p = result["policies"]
    impact = result["operational_impact"]
    return {
        "slug": "clinical_triage_routing",
        "runs": runs,
        **stats,
        "quality_metrics": {
            "selected_threshold": result["selected_threshold"],
            "test_cases": result["test_count"],
            "selective_accuracy": p["selective"]["accuracy"],
            "vote_only_accuracy": p["vote"]["accuracy"],
            "fixed_debate_accuracy": p["fixed"]["accuracy"],
            "selective_no_verifier_accuracy": p["selective_no_verifier"]["accuracy"],
            "selective_ungated_accuracy": p["selective_ungated"]["accuracy"],
            "oracle_only_accuracy": p["oracle-only"]["accuracy"],
            "selective_calls": p["selective"]["calls"],
            "vote_only_calls": p["vote"]["calls"],
            "fixed_debate_calls": p["fixed"]["calls"],
            "selective_no_verifier_calls": p["selective_no_verifier"]["calls"],
            "selective_ungated_calls": p["selective_ungated"]["calls"],
            "calls_saved_vs_fixed": impact["calls_saved_vs_fixed"],
            "call_reduction_pct": impact["call_reduction_pct"],
            "selective_harmful_flips": p["selective"]["harmful_flips"],
            "fixed_harmful_flips": p["fixed"]["harmful_flips"],
            "selective_ungated_harmful_flips": p["selective_ungated"]["harmful_flips"],
            "harmful_flips_avoided_vs_fixed": impact["harmful_flips_avoided_vs_fixed"],
            "harmful_flips_avoided_vs_ungated": impact["harmful_flips_avoided_vs_ungated"],
            "oracle_headroom": impact["oracle_accuracy_headroom"],
            "oracle_verified": oracle_check["verified"],
        },
        "baseline": baselines,
    }


def _benchmark_ci(runs: int, seed: int) -> dict[str, Any]:
    val_runs, test_runs = build_ci_flaky_dataset(seed=seed)
    test_cases = tuple(r.case for r in test_runs)

    result, stats = _time_callable(
        lambda: run_ci_flaky_triage(val_runs, test_runs, seed=seed),
        runs,
    )
    oracle_check = verify_use_case_oracle("ci_flaky_triage", result, seed=seed)
    default_summary = result["default_summary"]
    baselines = _benchmark_baselines(
        test_cases,
        limit=result["default_limit"],
        threshold=default_summary["selected_threshold"],
        runs=runs,
    )

    p = default_summary["policies"]
    return {
        "slug": "ci_flaky_triage",
        "runs": runs,
        **stats,
        "quality_metrics": {
            "default_limit": result["default_limit"],
            "selected_threshold": default_summary["selected_threshold"],
            "test_cases": result["test_count"],
            "selective_accuracy": p["selective"]["accuracy"],
            "vote_only_accuracy": p["vote"]["accuracy"],
            "fixed_debate_accuracy": p["fixed"]["accuracy"],
            "selective_no_verifier_accuracy": p["selective_no_verifier"]["accuracy"],
            "selective_ungated_accuracy": p["selective_ungated"]["accuracy"],
            "oracle_only_accuracy": p["oracle-only"]["accuracy"],
            "selective_calls": p["selective"]["calls"],
            "vote_only_calls": p["vote"]["calls"],
            "fixed_debate_calls": p["fixed"]["calls"],
            "selective_no_verifier_calls": p["selective_no_verifier"]["calls"],
            "selective_ungated_calls": p["selective_ungated"]["calls"],
            "calls_saved_vs_fixed": default_summary["calls_saved_vs_fixed"],
            "call_reduction_pct": default_summary["call_reduction_pct"],
            "selective_harmful_flips": p["selective"]["harmful_flips"],
            "fixed_harmful_flips": p["fixed"]["harmful_flips"],
            "selective_ungated_harmful_flips": p["selective_ungated"]["harmful_flips"],
            "harmful_flips_avoided_vs_fixed": default_summary["harmful_flips_avoided_vs_fixed"],
            "harmful_flips_avoided_vs_ungated": default_summary["harmful_flips_avoided_vs_ungated"],
            "oracle_headroom": default_summary["oracle_accuracy_headroom"],
            "trace_exhausted_count": default_summary["stopping_reasons"]["selective"]["trace exhausted"],
            "oracle_verified": oracle_check["verified"],
        },
        "baseline": baselines,
    }


def _benchmark_compliance(runs: int, seed: int) -> dict[str, Any]:
    queues = build_compliance_queues(seed=seed)

    result, stats = _time_callable(
        lambda: run_compliance_queue_audit(queues, seed=seed),
        runs,
    )
    oracle_check = verify_use_case_oracle("compliance_queue_audit", result, seed=seed)
    selected_thresholds = {
        row["queue_id"]: row["selected_threshold"]
        for row in sorted(result["queue_governance_ranking"], key=lambda r: r["queue_id"])
    }
    baselines = _benchmark_multi_queue_baselines(
        queues,
        selected_thresholds,
        runs=runs,
    )

    p = result["portfolio_policies"]
    impact = result["portfolio_impact"]
    return {
        "slug": "compliance_queue_audit",
        "runs": runs,
        **stats,
        "quality_metrics": {
            "queue_count": result["queue_count"],
            "selected_thresholds": selected_thresholds,
            "test_cases": result["total_test_cases"],
            "selective_accuracy": p["selective"]["accuracy"],
            "vote_only_accuracy": p["vote"]["accuracy"],
            "fixed_debate_accuracy": p["fixed"]["accuracy"],
            "selective_no_verifier_accuracy": p["selective_no_verifier"]["accuracy"],
            "selective_ungated_accuracy": p["selective_ungated"]["accuracy"],
            "oracle_only_accuracy": p["oracle-only"]["accuracy"],
            "selective_calls": p["selective"]["calls"],
            "vote_only_calls": p["vote"]["calls"],
            "fixed_debate_calls": p["fixed"]["calls"],
            "selective_no_verifier_calls": p["selective_no_verifier"]["calls"],
            "selective_ungated_calls": p["selective_ungated"]["calls"],
            "calls_saved_vs_fixed": impact["total_calls_saved_vs_fixed"],
            "call_reduction_pct": impact["call_reduction_pct"],
            "selective_harmful_flips": p["selective"]["harmful_flips"],
            "fixed_harmful_flips": p["fixed"]["harmful_flips"],
            "selective_ungated_harmful_flips": p["selective_ungated"]["harmful_flips"],
            "harmful_flips_avoided_vs_fixed": impact["total_harmful_flips_avoided_vs_fixed"],
            "harmful_flips_avoided_vs_ungated": impact["total_harmful_flips_avoided_vs_ungated"],
            "queues_selective_within_budget": impact["queues_selective_within_budget"],
            "queues_fixed_within_budget": impact["queues_fixed_within_budget"],
            "oracle_headroom": impact["oracle_accuracy_headroom"],
            "oracle_verified": oracle_check["verified"],
        },
        "baseline": baselines,
    }


def run_benchmarks(runs: int = 20, seed: int = 42) -> dict[str, Any]:
    """Run all three offline use-case benchmarks with independent oracle checks."""
    require_int(runs, "runs", minimum=1)
    require_int(seed, "seed")
    memory_measurement_mode = (
        "active_caller_retained_delta" if tracemalloc.is_tracing() else "peak"
    )
    entries = [
        _benchmark_clinical(runs=runs, seed=seed),
        _benchmark_ci(runs=runs, seed=seed),
        _benchmark_compliance(runs=runs, seed=seed),
    ]
    return deep_copy_json(
        {
            "seed": seed,
            "runs": runs,
            "memory_measurement_mode": memory_measurement_mode,
            "benchmarks": entries,
        }
    )


def _format_table(report: dict[str, Any]) -> str:
    lines = [
        f"Selective Debate Benchmarks (runs={report['runs']}, seed={report['seed']})",
        "=" * 76,
        f"{'Use Case':26} {'Mean ms':>8} {'P95 ms':>8} {'Sel Acc':>8} {'Vote':>7} {'Fixed':>7} {'Calls Saved':>12}",
        "-" * 76,
    ]
    for entry in report["benchmarks"]:
        q = entry["quality_metrics"]
        lines.append(
            f"{entry['slug']:26} {entry['mean_ms']:8.3f} {entry['p95_ms']:8.3f} "
            f"{q['selective_accuracy']:7.1%} {q['vote_only_accuracy']:7.1%} "
            f"{q['fixed_debate_accuracy']:7.1%} {q['calls_saved_vs_fixed']:>6} ({q['call_reduction_pct']:4.1f}%)"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run offline selective-debate use-case benchmarks"
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="emit structured JSON output",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=20,
        help="number of timed benchmark iterations (>= 1)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="deterministic random seed (integer)",
    )
    args = parser.parse_args(argv)
    try:
        report = run_benchmarks(runs=args.runs, seed=args.seed)
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))

    if args.as_json:
        print(json.dumps(report, indent=2))
    else:
        print(_format_table(report))


if __name__ == "__main__":
    main()
