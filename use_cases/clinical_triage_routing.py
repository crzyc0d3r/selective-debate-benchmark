"""Use Case 1: Clinical Triage & Lab-Verifier Gate Routing.

Five diagnostic reasoning agents independently assign emergency acuity levels
(A=Resuscitation through E=Non-Urgent). Encounters with structured lab panels
(verifier=True) may trigger selective revision rounds when the panel is split,
while unstructured intake-only encounters (verifier=False) halt at the initial
ballot to prevent unverified diagnostic drift.
"""

from dataclasses import dataclass
import math
import random
from typing import Any

from debate.benchmark import Case, benchmark, score
from debate.policies import PANEL, THRESHOLDS, Trace, tally

from ._validation import (
    CANONICAL_REASONS,
    clamp_unit,
    clone_case,
    deep_copy_json,
    make_ballot_from_counts,
    mean_float,
    pick_distinct_labels,
    reason_distribution,
    require_bool,
    require_float,
    require_int,
    require_nonempty_str,
    require_sequence,
    run_ungated_selective_ablation,
    run_verifier_disabled_ablation,
    safe_ratio,
    score_to_dict,
    validate_disjoint_ids,
    verify_label_non_leakage,
)

ACUITY_LEVELS: tuple[str, ...] = ("A", "B", "C", "D", "E")
ACUITY_SEVERITY: dict[str, float] = {
    "A": 5.0,
    "B": 4.0,
    "C": 3.0,
    "D": 2.0,
    "E": 1.0,
}
SYMPTOM_CLUSTERS: tuple[str, ...] = (
    "cardiopulmonary",
    "neurological",
    "sepsis_screen",
    "trauma",
    "routine_intake",
)
ACUITY_CLUSTER_POOLS: dict[str, tuple[str, ...]] = {
    "A": ("cardiopulmonary", "neurological", "sepsis_screen", "trauma"),
    "B": ("cardiopulmonary", "neurological", "sepsis_screen", "trauma"),
    "C": ("sepsis_screen", "trauma", "neurological"),
    "D": ("routine_intake", "trauma"),
    "E": ("routine_intake",),
}


@dataclass(frozen=True)
class ClinicalEncounter:
    """Single clinical triage encounter with a five-agent ballot trace."""

    encounter_id: str
    case: Case
    patient_risk_factor: float
    has_lab_panel: bool
    symptom_cluster: str

    def __post_init__(self) -> None:
        require_nonempty_str(self.encounter_id, "encounter_id")
        if not isinstance(self.case, Case):
            raise ValueError("case must be a Case instance")
        if self.case.key != self.encounter_id:
            raise ValueError(
                f"encounter_id {self.encounter_id!r} must match case.key {self.case.key!r}"
            )
        require_float(
            self.patient_risk_factor,
            "patient_risk_factor",
            minimum=0.0,
            maximum=1.0,
        )
        require_bool(self.has_lab_panel, "has_lab_panel")
        if self.has_lab_panel != self.case.trace.verifier:
            raise ValueError("has_lab_panel must match case.trace.verifier")
        require_nonempty_str(self.symptom_cluster, "symptom_cluster")


def _clone_encounter(item: Any) -> ClinicalEncounter:
    if not isinstance(item, ClinicalEncounter):
        raise ValueError(
            f"expected ClinicalEncounter instance, got {type(item).__name__}"
        )
    return ClinicalEncounter(
        encounter_id=item.encounter_id,
        case=clone_case(item.case),
        patient_risk_factor=float(item.patient_risk_factor),
        has_lab_panel=item.has_lab_panel,
        symptom_cluster=item.symptom_cluster,
    )


def _build_encounter_archetype(
    rng: random.Random,
    encounter_id: str,
    archetype: str,
) -> ClinicalEncounter:
    truth, wrong, alt, alt2 = pick_distinct_labels(rng, ACUITY_LEVELS, 4)
    cluster_pool = ACUITY_CLUSTER_POOLS[truth]
    cluster = cluster_pool[rng.randrange(len(cluster_pool))]
    risk = round(rng.uniform(0.15, 0.98), 4)

    if archetype == "strong_herd_flip":
        r0 = make_ballot_from_counts(rng, [(truth, 4), (wrong, 1)])
        r1 = make_ballot_from_counts(rng, [(truth, 2), (wrong, 3)])
        r2 = wrong * PANEL
        verifier = True
        rounds = (r0, r1, r2)
    elif archetype == "verified_split_r1":
        r0 = make_ballot_from_counts(rng, [(wrong, 2), (alt, 2), (truth, 1)])
        r1 = make_ballot_from_counts(rng, [(truth, 4), (wrong, 1)])
        if rng.random() < 0.5:
            r2 = make_ballot_from_counts(rng, [(wrong, 3), (truth, 2)])
        else:
            r2 = truth * PANEL
        verifier = True
        rounds = (r0, r1, r2)
    elif archetype == "verified_narrow_3_2":
        r0 = make_ballot_from_counts(rng, [(wrong, 3), (truth, 2)])
        r1 = make_ballot_from_counts(rng, [(truth, 4), (wrong, 1)])
        r2 = truth * PANEL
        verifier = True
        rounds = (r0, r1, r2)
    elif archetype == "unverified_intake_drift":
        r0 = make_ballot_from_counts(rng, [(truth, 3), (wrong, 2)])
        r1 = make_ballot_from_counts(rng, [(wrong, 4), (truth, 1)])
        r2 = wrong * PANEL
        verifier = False
        rounds = (r0, r1, r2)
    elif archetype == "truncated_urgent":
        r0 = make_ballot_from_counts(rng, [(truth, 2), (wrong, 1), (alt, 1), (alt2, 1)])
        verifier = True
        rounds = (r0,)
    elif archetype == "persistent_disagreement":
        r0 = make_ballot_from_counts(rng, [(wrong, 2), (alt, 2), (truth, 1)])
        r1 = make_ballot_from_counts(rng, [(truth, 3), (wrong, 2)])
        r2 = make_ballot_from_counts(rng, [(truth, 3), (wrong, 2)])
        verifier = True
        rounds = (r0, r1, r2)
    elif archetype == "unanimous_stable":
        r0 = truth * PANEL
        verifier = True
        rounds = (r0, r0, r0)
    elif archetype == "stable_error":
        r0 = make_ballot_from_counts(rng, [(wrong, 4), (truth, 1)])
        r1 = make_ballot_from_counts(rng, [(truth, 3), (wrong, 2)])
        r2 = truth * PANEL
        verifier = True
        rounds = (r0, r1, r2)
    elif archetype == "early_verified_flip":
        r0 = make_ballot_from_counts(rng, [(truth, 2), (wrong, 1), (alt, 1), (alt2, 1)])
        r1 = make_ballot_from_counts(rng, [(wrong, 4), (truth, 1)])
        r2 = make_ballot_from_counts(rng, [(truth, 3), (wrong, 2)])
        verifier = True
        rounds = (r0, r1, r2)
    else:
        raise ValueError(f"unknown archetype: {archetype!r}")

    case = Case(encounter_id, Trace(rounds, verifier), truth)
    return ClinicalEncounter(
        encounter_id=encounter_id,
        case=case,
        patient_risk_factor=risk,
        has_lab_panel=verifier,
        symptom_cluster=cluster,
    )


def _archetype_schedule(size: int, rng: random.Random) -> list[str]:
    # Stratified base ensures all operational regimes appear, with weighted
    # stochastic sampling for realistic seed-to-seed cohort variation.
    archetypes = (
        "strong_herd_flip",
        "verified_split_r1",
        "verified_narrow_3_2",
        "unverified_intake_drift",
        "truncated_urgent",
        "persistent_disagreement",
        "unanimous_stable",
        "stable_error",
        "early_verified_flip",
    )
    weights = (22, 22, 16, 15, 7, 4, 5, 5, 4)
    if size <= len(archetypes):
        items = rng.choices(archetypes, weights=weights, k=size)
    else:
        items = list(archetypes) + rng.choices(
            archetypes, weights=weights, k=size - len(archetypes)
        )
    rng.shuffle(items)
    return items


def build_clinical_triage_dataset(
    seed: int = 42,
    validation_size: int = 24,
    test_size: int = 48,
) -> tuple[tuple[ClinicalEncounter, ...], tuple[ClinicalEncounter, ...]]:
    """Deterministically build held-out validation and test clinical cohorts."""
    require_int(seed, "seed")
    require_int(validation_size, "validation_size", minimum=1)
    require_int(test_size, "test_size", minimum=1)

    rng = random.Random(seed)
    val_archetypes = _archetype_schedule(validation_size, rng)
    test_archetypes = _archetype_schedule(test_size, rng)

    validation = tuple(
        _build_encounter_archetype(rng, f"val-enc-{idx + 1:03d}", arch)
        for idx, arch in enumerate(val_archetypes)
    )
    test = tuple(
        _build_encounter_archetype(rng, f"test-enc-{idx + 1:03d}", arch)
        for idx, arch in enumerate(test_archetypes)
    )
    return validation, test


def compute_escalation_score(
    encounter: ClinicalEncounter,
    predicted_acuity: str,
    revisions: int,
    reason: str,
) -> float:
    """Compute observable clinician-review priority without using ground-truth labels."""
    if not isinstance(encounter, ClinicalEncounter):
        raise ValueError(
            f"encounter must be a ClinicalEncounter instance, got {type(encounter).__name__}"
        )
    if (
        not isinstance(predicted_acuity, str)
        or len(predicted_acuity) != 1
        or not ("A" <= predicted_acuity <= "Z")
    ):
        raise ValueError(
            f"predicted_acuity must be a single uppercase A-Z letter, got {predicted_acuity!r}"
        )
    require_int(revisions, "revisions", minimum=0)
    require_nonempty_str(reason, "reason")
    if reason not in CANONICAL_REASONS:
        raise ValueError(f"reason must be one of {CANONICAL_REASONS}, got {reason!r}")
    risk = require_float(
        encounter.patient_risk_factor,
        "patient_risk_factor",
        minimum=0.0,
        maximum=1.0,
    )
    _, initial_top_count = tally(encounter.case.trace.rounds[0])
    require_int(initial_top_count, "initial_plurality_count", minimum=1, maximum=PANEL)
    disagreement = clamp_unit((PANEL - initial_top_count) / float(PANEL - 1))
    acuity_weight = ACUITY_SEVERITY.get(predicted_acuity, 1.0)
    unverified_bonus = 1.5 if reason == "no verifier" else 0.0
    unresolved_bonus = (
        1.2
        if reason in ("round limit", "trace exhausted")
        else 0.3 * float(revisions)
    )
    return round(
        math.fsum(
            [
                acuity_weight * (1.0 + risk),
                2.5 * disagreement,
                unverified_bonus,
                unresolved_bonus,
            ]
        ),
        6,
    )


def run_clinical_triage_routing(
    validation: tuple[ClinicalEncounter, ...] | list[ClinicalEncounter] | None = None,
    test: tuple[ClinicalEncounter, ...] | list[ClinicalEncounter] | None = None,
    *,
    seed: int = 42,
    limit: int = 2,
    cost_per_call_usd: float = 0.012,
    latency_ms_per_round: float = 420.0,
) -> dict[str, Any]:
    """Run threshold calibration, selective triage replay, and clinician risk ranking."""
    require_int(seed, "seed")
    require_int(limit, "limit", minimum=0)
    cost_usd = require_float(cost_per_call_usd, "cost_per_call_usd", exclusive_min=0.0)
    round_latency = require_float(
        latency_ms_per_round, "latency_ms_per_round", exclusive_min=0.0
    )

    if (validation is None) != (test is None):
        raise ValueError("validation and test must either both be provided or both be None")

    if validation is None and test is None:
        val_encounters, test_encounters = build_clinical_triage_dataset(seed=seed)
    else:
        raw_val = require_sequence(validation, "validation")
        raw_test = require_sequence(test, "test")
        val_encounters = tuple(_clone_encounter(item) for item in raw_val)
        test_encounters = tuple(_clone_encounter(item) for item in raw_test)

    validate_disjoint_ids(
        tuple(e.encounter_id for e in val_encounters),
        tuple(e.encounter_id for e in test_encounters),
        "validation",
        "test",
    )

    val_cases = tuple(e.case for e in val_encounters)
    test_cases = tuple(e.case for e in test_encounters)

    selected_threshold, calibration_scores, policy_decisions = benchmark(
        val_cases, test_cases, limit=limit
    )
    no_verifier_decisions = run_verifier_disabled_ablation(
        test_cases, limit=limit, threshold=selected_threshold
    )
    ungated_decisions = run_ungated_selective_ablation(
        test_cases, limit=limit, threshold=selected_threshold
    )
    leakage_report = verify_label_non_leakage(
        val_cases, test_cases, limit, selected_threshold, policy_decisions
    )

    vote_score = score(test_cases, policy_decisions["vote"])
    fixed_score = score(test_cases, policy_decisions["fixed"])
    selective_score = score(test_cases, policy_decisions["selective"])
    no_verifier_score = score(test_cases, no_verifier_decisions)
    ungated_score = score(test_cases, ungated_decisions)
    oracle_score = score(test_cases, policy_decisions["oracle-only"])

    def _mean_latency(decisions) -> float:
        return round(
            mean_float([(d.revisions + 1) * round_latency for d in decisions]),
            3,
        )

    policies_summary: dict[str, Any] = {
        "vote": {
            **score_to_dict(vote_score),
            "estimated_cost_usd": round(vote_score.calls * cost_usd, 4),
            "mean_latency_ms": _mean_latency(policy_decisions["vote"]),
            "diagnostic_only": False,
        },
        "fixed": {
            **score_to_dict(fixed_score),
            "estimated_cost_usd": round(fixed_score.calls * cost_usd, 4),
            "mean_latency_ms": _mean_latency(policy_decisions["fixed"]),
            "diagnostic_only": False,
        },
        "selective": {
            **score_to_dict(selective_score),
            "estimated_cost_usd": round(selective_score.calls * cost_usd, 4),
            "mean_latency_ms": _mean_latency(policy_decisions["selective"]),
            "diagnostic_only": False,
        },
        "selective_no_verifier": {
            **score_to_dict(no_verifier_score),
            "estimated_cost_usd": round(no_verifier_score.calls * cost_usd, 4),
            "mean_latency_ms": _mean_latency(no_verifier_decisions),
            "diagnostic_only": False,
        },
        "selective_ungated": {
            **score_to_dict(ungated_score),
            "estimated_cost_usd": round(ungated_score.calls * cost_usd, 4),
            "mean_latency_ms": _mean_latency(ungated_decisions),
            "diagnostic_only": False,
        },
        "oracle-only": {
            **score_to_dict(oracle_score),
            "estimated_cost_usd": round(oracle_score.calls * cost_usd, 4),
            "mean_latency_ms": _mean_latency(policy_decisions["oracle-only"]),
            "diagnostic_only": True,
        },
    }

    ranking_rows: list[dict[str, Any]] = []
    for encounter, decision in zip(test_encounters, policy_decisions["selective"]):
        esc_score = compute_escalation_score(
            encounter, decision.answer, decision.revisions, decision.reason
        )
        _, initial_top_count = tally(encounter.case.trace.rounds[0])
        needs_review = (
            decision.reason in ("no verifier", "round limit", "trace exhausted")
            or initial_top_count < selected_threshold
            or decision.answer in ("A", "B")
        )
        ranking_rows.append(
            {
                "encounter_id": encounter.encounter_id,
                "symptom_cluster": encounter.symptom_cluster,
                "predicted_acuity": decision.answer,
                "patient_risk_factor": round(encounter.patient_risk_factor, 4),
                "has_lab_panel": encounter.has_lab_panel,
                "escalation_score": esc_score,
                "revisions": decision.revisions,
                "calls": decision.calls,
                "reason": decision.reason,
                "needs_clinician_review": needs_review,
            }
        )

    escalation_ranking = sorted(
        ranking_rows,
        key=lambda row: (-row["escalation_score"], row["encounter_id"]),
    )

    calls_saved_vs_fixed = fixed_score.calls - selective_score.calls
    calibration_table = {
        name: {
            "threshold": p,
            **score_to_dict(calibration_scores[p]),
            "selected": p == selected_threshold,
        }
        for name, p in THRESHOLDS.items()
    }

    payload = {
        "slug": "clinical_triage_routing",
        "title": "Clinical Triage & Lab-Verifier Gate Routing",
        "seed": seed,
        "limit": limit,
        "validation_count": len(val_cases),
        "test_count": len(test_cases),
        "lab_verified_rate": round(
            safe_ratio(sum(1 for e in test_encounters if e.has_lab_panel), len(test_encounters)),
            6,
        ),
        "selected_threshold": selected_threshold,
        "calibration": calibration_table,
        "policies": policies_summary,
        "reason_counts": reason_distribution(policy_decisions["selective"]),
        "operational_impact": {
            "calls_saved_vs_fixed": calls_saved_vs_fixed,
            "call_reduction_pct": round(
                safe_ratio(max(0, calls_saved_vs_fixed), fixed_score.calls) * 100.0,
                4,
            ),
            "cost_saved_usd_vs_fixed": round(calls_saved_vs_fixed * cost_usd, 4),
            "harmful_flips_avoided_vs_fixed": fixed_score.harmful_flips - selective_score.harmful_flips,
            "harmful_flips_avoided_vs_ungated": (
                ungated_score.harmful_flips - selective_score.harmful_flips
            ),
            "accuracy_gain_vs_vote": round(selective_score.accuracy - vote_score.accuracy, 6),
            "accuracy_gain_vs_fixed": round(selective_score.accuracy - fixed_score.accuracy, 6),
            "accuracy_gain_vs_no_verifier": round(
                selective_score.accuracy - no_verifier_score.accuracy, 6
            ),
            "accuracy_gain_vs_ungated": round(
                selective_score.accuracy - ungated_score.accuracy, 6
            ),
            "verifier_gated_count": sum(1 for e in test_encounters if not e.has_lab_panel),
            "oracle_accuracy_headroom": round(
                max(0.0, oracle_score.accuracy - selective_score.accuracy), 6
            ),
        },
        "clinician_review_flagged_count": sum(
            1 for row in escalation_ranking if row["needs_clinician_review"]
        ),
        "escalation_ranking": escalation_ranking,
        "label_leakage_check": leakage_report,
    }
    return deep_copy_json(payload)
