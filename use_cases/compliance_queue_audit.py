"""Use Case 3: Multi-Queue Compliance Governance & Call-Budget Calibration.

Multi-tenant compliance queues (payments fraud, AML screening, content policy,
KYC onboarding) operate under heterogeneous automated verifier coverage,
per-queue agent call budgets, and minimum accuracy SLAs. Each queue calibrates
its stopping rule on a disjoint held-out validation split and evaluates
majority (P=3), supermajority (P=4), and unanimity (P=5) alongside vote-only,
fixed debate, verifier-disabled ablation, and an isolated oracle diagnostic.
"""

from dataclasses import dataclass
import math
import random
from typing import Any

from debate.benchmark import Case, Score, benchmark, score
from debate.policies import PANEL, THRESHOLDS, Trace, replay

from ._validation import (
    clamp_unit,
    clone_case,
    deep_copy_json,
    make_ballot_from_counts,
    pick_distinct_labels,
    reason_distribution,
    require_float,
    require_int,
    require_nonempty_str,
    require_sequence,
    run_ungated_selective_ablation,
    run_verifier_disabled_ablation,
    safe_ratio,
    score_to_dict,
    validate_disjoint_ids,
    validate_unique_ids,
    verify_label_non_leakage,
)

DISPOSITION_CODES: tuple[str, ...] = ("A", "B", "C", "D", "E")


@dataclass(frozen=True)
class ComplianceQueueSpec:
    """Configuration and disjoint validation/test splits for one compliance queue."""

    queue_id: str
    validation: tuple[Case, ...]
    test: tuple[Case, ...]
    max_calls: int
    min_accuracy: float
    materiality_weight: float
    limit: int = 2

    def __post_init__(self) -> None:
        require_nonempty_str(self.queue_id, "queue_id")
        val_seq = require_sequence(self.validation, f"{self.queue_id}.validation")
        test_seq = require_sequence(self.test, f"{self.queue_id}.test")
        for item in val_seq:
            if not isinstance(item, Case):
                raise ValueError(f"{self.queue_id}.validation must contain Case instances")
        for item in test_seq:
            if not isinstance(item, Case):
                raise ValueError(f"{self.queue_id}.test must contain Case instances")
        validate_disjoint_ids(
            tuple(c.key for c in val_seq),
            tuple(c.key for c in test_seq),
            f"{self.queue_id}.validation",
            f"{self.queue_id}.test",
        )
        require_int(self.max_calls, f"{self.queue_id}.max_calls", minimum=1)
        require_float(
            self.min_accuracy,
            f"{self.queue_id}.min_accuracy",
            exclusive_min=0.0,
            maximum=1.0,
        )
        require_float(
            self.materiality_weight,
            f"{self.queue_id}.materiality_weight",
            exclusive_min=0.0,
            maximum=100.0,
        )
        require_int(self.limit, f"{self.queue_id}.limit", minimum=0)
        object.__setattr__(self, "validation", tuple(clone_case(c) for c in val_seq))
        object.__setattr__(self, "test", tuple(clone_case(c) for c in test_seq))


def _clone_queue_spec(item: Any) -> ComplianceQueueSpec:
    if not isinstance(item, ComplianceQueueSpec):
        raise ValueError(
            f"expected ComplianceQueueSpec instance, got {type(item).__name__}"
        )
    return ComplianceQueueSpec(
        queue_id=item.queue_id,
        validation=tuple(clone_case(c) for c in item.validation),
        test=tuple(clone_case(c) for c in item.test),
        max_calls=item.max_calls,
        min_accuracy=float(item.min_accuracy),
        materiality_weight=float(item.materiality_weight),
        limit=item.limit,
    )


def _build_compliance_case(
    rng: random.Random,
    case_id: str,
    archetype: str,
) -> Case:
    truth, wrong, alt, alt2 = pick_distinct_labels(rng, DISPOSITION_CODES, 4)

    if archetype == "strong_herd_flip":
        r0 = make_ballot_from_counts(rng, [(truth, 4), (wrong, 1)])
        r1 = make_ballot_from_counts(rng, [(wrong, 3), (truth, 2)])
        r2 = wrong * PANEL
        return Case(case_id, Trace((r0, r1, r2), True), truth)
    if archetype == "verified_split_r1":
        r0 = make_ballot_from_counts(rng, [(wrong, 2), (alt, 2), (truth, 1)])
        r1 = make_ballot_from_counts(rng, [(truth, 4), (wrong, 1)])
        r2 = (
            make_ballot_from_counts(rng, [(wrong, 3), (truth, 2)])
            if rng.random() < 0.5
            else truth * PANEL
        )
        return Case(case_id, Trace((r0, r1, r2), True), truth)
    if archetype == "verified_narrow_3_2":
        r0 = make_ballot_from_counts(rng, [(wrong, 3), (truth, 2)])
        r1 = make_ballot_from_counts(rng, [(truth, 4), (wrong, 1)])
        r2 = truth * PANEL
        return Case(case_id, Trace((r0, r1, r2), True), truth)
    if archetype == "clean_majority_3_2":
        r0 = make_ballot_from_counts(rng, [(truth, 3), (wrong, 2)])
        r1 = make_ballot_from_counts(rng, [(truth, 4), (wrong, 1)])
        r2 = truth * PANEL
        return Case(case_id, Trace((r0, r1, r2), True), truth)
    if archetype == "unverified_subjective_drift":
        r0 = make_ballot_from_counts(rng, [(truth, 3), (wrong, 2)])
        r1 = make_ballot_from_counts(rng, [(wrong, 4), (truth, 1)])
        r2 = wrong * PANEL
        return Case(case_id, Trace((r0, r1, r2), False), truth)
    if archetype == "unverified_split_noisy":
        r0 = make_ballot_from_counts(rng, [(truth, 2), (wrong, 1), (alt, 1), (alt2, 1)])
        r1 = make_ballot_from_counts(rng, [(wrong, 3), (truth, 2)])
        r2 = wrong * PANEL
        return Case(case_id, Trace((r0, r1, r2), False), truth)
    if archetype == "truncated_audit":
        r0 = make_ballot_from_counts(rng, [(truth, 2), (wrong, 1), (alt, 1), (alt2, 1)])
        return Case(case_id, Trace((r0,), True), truth)
    if archetype == "stable_error":
        r0 = make_ballot_from_counts(rng, [(wrong, 4), (truth, 1)])
        r1 = make_ballot_from_counts(rng, [(truth, 3), (wrong, 2)])
        r2 = truth * PANEL
        return Case(case_id, Trace((r0, r1, r2), True), truth)
    raise ValueError(f"unknown archetype: {archetype!r}")


def _build_split_from_cycle(
    rng: random.Random,
    prefix: str,
    size: int,
    cycle: tuple[str, ...],
) -> tuple[Case, ...]:
    unique_types = tuple(dict.fromkeys(cycle))
    if size <= len(unique_types):
        archetypes = rng.choices(cycle, k=size)
    else:
        archetypes = list(unique_types) + rng.choices(cycle, k=size - len(unique_types))
    rng.shuffle(archetypes)
    return tuple(
        _build_compliance_case(rng, f"{prefix}-{idx + 1:03d}", arch)
        for idx, arch in enumerate(archetypes)
    )


def build_compliance_queues(
    seed: int = 42,
    validation_size: int = 20,
    test_size: int = 36,
) -> tuple[ComplianceQueueSpec, ...]:
    """Deterministically build four heterogeneous multi-tenant compliance queues."""
    require_int(seed, "seed")
    require_int(validation_size, "validation_size", minimum=1)
    require_int(test_size, "test_size", minimum=1)

    rng = random.Random(seed)
    queue_profiles: tuple[tuple[str, int, float, float, tuple[str, ...]], ...] = (
        (
            "payments_fraud",
            max(test_size * 10, 10),
            0.85,
            4.2,
            (
                "strong_herd_flip",
                "verified_split_r1",
                "verified_narrow_3_2",
                "strong_herd_flip",
                "verified_split_r1",
                "unverified_subjective_drift",
                "truncated_audit",
                "verified_narrow_3_2",
                "strong_herd_flip",
                "stable_error",
            ),
        ),
        (
            "aml_screening",
            max(test_size * 10, 10),
            0.85,
            5.0,
            (
                "verified_split_r1",
                "strong_herd_flip",
                "verified_narrow_3_2",
                "unverified_subjective_drift",
                "verified_split_r1",
                "strong_herd_flip",
                "verified_narrow_3_2",
                "truncated_audit",
                "unverified_split_noisy",
                "stable_error",
            ),
        ),
        (
            "content_policy",
            max(test_size * 8, 10),
            0.80,
            2.4,
            (
                "unverified_subjective_drift",
                "unverified_split_noisy",
                "unverified_subjective_drift",
                "verified_split_r1",
                "unverified_subjective_drift",
                "strong_herd_flip",
                "unverified_split_noisy",
                "verified_narrow_3_2",
                "unverified_subjective_drift",
                "truncated_audit",
            ),
        ),
        (
            "kyc_onboarding",
            max(test_size * 9, 10),
            0.85,
            3.2,
            (
                "clean_majority_3_2",
                "strong_herd_flip",
                "verified_split_r1",
                "clean_majority_3_2",
                "strong_herd_flip",
                "verified_split_r1",
                "unverified_subjective_drift",
                "clean_majority_3_2",
                "truncated_audit",
                "stable_error",
            ),
        ),
    )

    queues: list[ComplianceQueueSpec] = []
    for queue_id, max_calls, min_accuracy, materiality, cycle in queue_profiles:
        validation = _build_split_from_cycle(
            rng, f"{queue_id}-val", validation_size, cycle
        )
        test = _build_split_from_cycle(rng, f"{queue_id}-test", test_size, cycle)
        queues.append(
            ComplianceQueueSpec(
                queue_id=queue_id,
                validation=validation,
                test=test,
                max_calls=max_calls,
                min_accuracy=min_accuracy,
                materiality_weight=materiality,
                limit=2,
            )
        )
    return tuple(queues)


def compute_governance_priority(
    *,
    materiality_weight: float,
    selective_score: Score,
    fixed_score: Score,
    vote_score: Score,
    max_calls: int,
    min_accuracy: float,
) -> float:
    """Compute domain governance priority score for ranking compliance queues."""
    mw = require_float(
        materiality_weight,
        "materiality_weight",
        exclusive_min=0.0,
        maximum=100.0,
    )
    for label, sc in (
        ("selective_score", selective_score),
        ("fixed_score", fixed_score),
        ("vote_score", vote_score),
    ):
        if not isinstance(sc, Score):
            raise ValueError(f"{label} must be a Score instance, got {type(sc).__name__}")
    mc = require_int(max_calls, "max_calls", minimum=1)
    ma = require_float(min_accuracy, "min_accuracy", exclusive_min=0.0, maximum=1.0)

    net_accuracy_gain = max(
        0.0,
        selective_score.accuracy - fixed_score.accuracy,
        selective_score.accuracy - vote_score.accuracy,
    )
    call_savings_ratio = safe_ratio(
        max(0, fixed_score.calls - selective_score.calls),
        fixed_score.calls,
    )
    harmful_flips_saved = max(
        0, fixed_score.harmful_flips - selective_score.harmful_flips
    )
    flip_avoidance_rate = clamp_unit(
        harmful_flips_saved / float(selective_score.total)
    )
    sla_gap = max(0.0, ma - selective_score.accuracy)
    budget_overrun_ratio = max(0.0, (selective_score.calls - mc) / float(mc))
    return round(
        math.fsum(
            [
                mw
                * (
                    1.0
                    + 3.0 * net_accuracy_gain
                    + 2.0 * call_savings_ratio
                    + 2.5 * flip_avoidance_rate
                ),
                4.0 * sla_gap,
                3.0 * budget_overrun_ratio,
            ]
        ),
        6,
    )


def run_compliance_queue_audit(
    queues: tuple[ComplianceQueueSpec, ...] | list[ComplianceQueueSpec] | None = None,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Calibrate, audit, and rank multi-tenant compliance queues against budgets & SLAs."""
    require_int(seed, "seed")
    if queues is None:
        validated_queues = build_compliance_queues(seed=seed)
    else:
        raw_queues = require_sequence(queues, "queues")
        validated_queues = tuple(_clone_queue_spec(q) for q in raw_queues)

    validate_unique_ids(tuple(q.queue_id for q in validated_queues), "queue")
    all_case_ids = tuple(
        c.key for q in validated_queues for split in (q.validation, q.test) for c in split
    )
    validate_unique_ids(all_case_ids, "portfolio case")

    queue_reports: list[dict[str, Any]] = []
    pooled_totals: dict[str, dict[str, int]] = {
        policy: {
            "correct": 0,
            "total": 0,
            "corrections": 0,
            "harmful_flips": 0,
            "calls": 0,
        }
        for policy in (
            "vote",
            "fixed",
            "selective",
            "selective_no_verifier",
            "selective_ungated",
            "oracle-only",
        )
    }

    for q in validated_queues:
        selected, cal_scores, results = benchmark(q.validation, q.test, limit=q.limit)
        no_verifier_decisions = run_verifier_disabled_ablation(
            q.test, limit=q.limit, threshold=selected
        )
        ungated_decisions = run_ungated_selective_ablation(
            q.test, limit=q.limit, threshold=selected
        )
        leakage = verify_label_non_leakage(
            q.validation, q.test, q.limit, selected, results
        )

        vote_score = score(q.test, results["vote"])
        fixed_score = score(q.test, results["fixed"])
        selective_score = score(q.test, results["selective"])
        no_verifier_score = score(q.test, no_verifier_decisions)
        ungated_score = score(q.test, ungated_decisions)
        oracle_score = score(q.test, results["oracle-only"])

        for policy_name, sc in (
            ("vote", vote_score),
            ("fixed", fixed_score),
            ("selective", selective_score),
            ("selective_no_verifier", no_verifier_score),
            ("selective_ungated", ungated_score),
            ("oracle-only", oracle_score),
        ):
            bucket = pooled_totals[policy_name]
            bucket["correct"] += sc.correct
            bucket["total"] += sc.total
            bucket["corrections"] += sc.corrections
            bucket["harmful_flips"] += sc.harmful_flips
            bucket["calls"] += sc.calls

        # Compare all three stopping rules (P=3, 4, 5) against queue budget & SLA
        threshold_comparison: dict[str, Any] = {}
        for rule_name, p in THRESHOLDS.items():
            rule_decisions = tuple(
                replay(c.trace, "selective", q.limit, p) for c in q.test
            )
            rule_score = score(q.test, rule_decisions)
            threshold_comparison[rule_name] = {
                "threshold": p,
                "calibrated_selected": p == selected,
                "validation": score_to_dict(cal_scores[p]),
                "test": score_to_dict(rule_score),
                "within_budget": rule_score.calls <= q.max_calls,
                "meets_sla": rule_score.accuracy >= q.min_accuracy,
            }

        priority = compute_governance_priority(
            materiality_weight=q.materiality_weight,
            selective_score=selective_score,
            fixed_score=fixed_score,
            vote_score=vote_score,
            max_calls=q.max_calls,
            min_accuracy=q.min_accuracy,
        )
        calls_saved = fixed_score.calls - selective_score.calls
        verifier_coverage = safe_ratio(
            sum(1 for c in q.test if c.trace.verifier), len(q.test)
        )

        queue_reports.append(
            {
                "queue_id": q.queue_id,
                "limit": q.limit,
                "validation_count": len(q.validation),
                "test_count": len(q.test),
                "verifier_coverage": round(verifier_coverage, 6),
                "max_calls": q.max_calls,
                "min_accuracy": round(q.min_accuracy, 6),
                "materiality_weight": round(q.materiality_weight, 4),
                "selected_threshold": selected,
                "threshold_comparison": threshold_comparison,
                "policies": {
                    "vote": {
                        **score_to_dict(vote_score),
                        "within_budget": vote_score.calls <= q.max_calls,
                        "meets_sla": vote_score.accuracy >= q.min_accuracy,
                        "diagnostic_only": False,
                    },
                    "fixed": {
                        **score_to_dict(fixed_score),
                        "within_budget": fixed_score.calls <= q.max_calls,
                        "meets_sla": fixed_score.accuracy >= q.min_accuracy,
                        "diagnostic_only": False,
                    },
                    "selective": {
                        **score_to_dict(selective_score),
                        "within_budget": selective_score.calls <= q.max_calls,
                        "meets_sla": selective_score.accuracy >= q.min_accuracy,
                        "diagnostic_only": False,
                    },
                    "selective_no_verifier": {
                        **score_to_dict(no_verifier_score),
                        "within_budget": no_verifier_score.calls <= q.max_calls,
                        "meets_sla": no_verifier_score.accuracy >= q.min_accuracy,
                        "diagnostic_only": False,
                    },
                    "selective_ungated": {
                        **score_to_dict(ungated_score),
                        "within_budget": ungated_score.calls <= q.max_calls,
                        "meets_sla": ungated_score.accuracy >= q.min_accuracy,
                        "diagnostic_only": False,
                    },
                    "oracle-only": {
                        **score_to_dict(oracle_score),
                        "within_budget": oracle_score.calls <= q.max_calls,
                        "meets_sla": oracle_score.accuracy >= q.min_accuracy,
                        "diagnostic_only": True,
                    },
                },
                "reason_counts": reason_distribution(results["selective"]),
                "calls_saved_vs_fixed": calls_saved,
                "call_reduction_pct": round(
                    safe_ratio(max(0, calls_saved), fixed_score.calls) * 100.0,
                    4,
                ),
                "harmful_flips_avoided_vs_fixed": (
                    fixed_score.harmful_flips - selective_score.harmful_flips
                ),
                "budget_utilization_selective": round(
                    selective_score.calls / float(q.max_calls), 6
                ),
                "governance_priority": priority,
                "label_leakage_check": leakage,
            }
        )

    queue_governance_ranking = sorted(
        queue_reports,
        key=lambda row: (-row["governance_priority"], row["queue_id"]),
    )

    pooled_policies: dict[str, Any] = {}
    for policy_name, totals in pooled_totals.items():
        pooled_score = Score(
            totals["correct"],
            totals["total"],
            totals["corrections"],
            totals["harmful_flips"],
            totals["calls"],
        )
        pooled_policies[policy_name] = {
            **score_to_dict(pooled_score),
            "diagnostic_only": policy_name == "oracle-only",
        }

    sel_calls = pooled_totals["selective"]["calls"]
    fix_calls = pooled_totals["fixed"]["calls"]
    sel_acc = clamp_unit(
        pooled_totals["selective"]["correct"] / float(pooled_totals["selective"]["total"])
    )
    vote_acc = clamp_unit(
        pooled_totals["vote"]["correct"] / float(pooled_totals["vote"]["total"])
    )
    fix_acc = clamp_unit(
        pooled_totals["fixed"]["correct"] / float(pooled_totals["fixed"]["total"])
    )
    no_ver_acc = clamp_unit(
        pooled_totals["selective_no_verifier"]["correct"]
        / float(pooled_totals["selective_no_verifier"]["total"])
    )
    ungated_acc = clamp_unit(
        pooled_totals["selective_ungated"]["correct"]
        / float(pooled_totals["selective_ungated"]["total"])
    )
    oracle_acc = clamp_unit(
        pooled_totals["oracle-only"]["correct"]
        / float(pooled_totals["oracle-only"]["total"])
    )

    payload = {
        "slug": "compliance_queue_audit",
        "title": "Multi-Queue Compliance Governance & Call-Budget Calibration",
        "seed": seed,
        "queue_count": len(validated_queues),
        "total_test_cases": pooled_totals["selective"]["total"],
        "portfolio_policies": pooled_policies,
        "portfolio_impact": {
            "total_calls_saved_vs_fixed": fix_calls - sel_calls,
            "call_reduction_pct": round(
                safe_ratio(max(0, fix_calls - sel_calls), fix_calls) * 100.0,
                4,
            ),
            "total_harmful_flips_avoided_vs_fixed": (
                pooled_totals["fixed"]["harmful_flips"]
                - pooled_totals["selective"]["harmful_flips"]
            ),
            "total_harmful_flips_avoided_vs_ungated": (
                pooled_totals["selective_ungated"]["harmful_flips"]
                - pooled_totals["selective"]["harmful_flips"]
            ),
            "accuracy_gain_vs_vote": round(sel_acc - vote_acc, 6),
            "accuracy_gain_vs_fixed": round(sel_acc - fix_acc, 6),
            "accuracy_gain_vs_no_verifier": round(sel_acc - no_ver_acc, 6),
            "accuracy_gain_vs_ungated": round(sel_acc - ungated_acc, 6),
            "oracle_accuracy_headroom": round(max(0.0, oracle_acc - sel_acc), 6),
            "queues_selective_within_budget": sum(
                1 for row in queue_reports if row["policies"]["selective"]["within_budget"]
            ),
            "queues_fixed_within_budget": sum(
                1 for row in queue_reports if row["policies"]["fixed"]["within_budget"]
            ),
            "queues_selective_meeting_sla": sum(
                1 for row in queue_reports if row["policies"]["selective"]["meets_sla"]
            ),
            "all_queues_non_leakage_verified": all(
                row["label_leakage_check"]["verified"] for row in queue_reports
            ),
        },
        "queue_governance_ranking": queue_governance_ranking,
    }
    return deep_copy_json(payload)
