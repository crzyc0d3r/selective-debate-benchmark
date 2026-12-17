"""Use Case 2: CI Failure Triage with Round-Limit Sweep & Timeout Handling.

Five automated incident-triage agents classify CI build failures into root-cause
categories (A=Code Regression, B=Flaky Test, C=Dependency Break,
D=Infra/Runner Outage, E=Config/Env Drift). Reproducible suites provide a
deterministic replay harness (verifier=True), non-deterministic infra outages
lack a verifier (verifier=False), and slow-agent timeouts yield truncated
transcripts that trigger trace exhaustion.
"""

from dataclasses import dataclass
import math
import random
from typing import Any

from debate.benchmark import Case, benchmark, score
from debate.policies import PANEL, THRESHOLDS, Trace, tally

from ._validation import (
    CANONICAL_REASONS,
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

FAILURE_BUCKETS: tuple[str, ...] = ("A", "B", "C", "D", "E")
CI_CATEGORIES: tuple[str, ...] = (
    "unit_suite",
    "integration_e2e",
    "build_compile",
    "infra_runner",
    "deploy_smoke",
)
CATEGORY_BASE_CRITICALITY: dict[str, float] = {
    "unit_suite": 2.2,
    "integration_e2e": 3.4,
    "build_compile": 4.2,
    "infra_runner": 3.8,
    "deploy_smoke": 4.6,
}


@dataclass(frozen=True)
class CiFailureRun:
    """Single CI failure run with a five-agent triage transcript."""

    run_id: str
    case: Case
    category: str
    pipeline_criticality: float
    timed_out: bool

    def __post_init__(self) -> None:
        require_nonempty_str(self.run_id, "run_id")
        if not isinstance(self.case, Case):
            raise ValueError("case must be a Case instance")
        if self.case.key != self.run_id:
            raise ValueError(
                f"run_id {self.run_id!r} must match case.key {self.case.key!r}"
            )
        require_nonempty_str(self.category, "category")
        require_float(
            self.pipeline_criticality,
            "pipeline_criticality",
            exclusive_min=0.0,
            maximum=10.0,
        )
        require_bool(self.timed_out, "timed_out")


def _clone_run(item: Any) -> CiFailureRun:
    if not isinstance(item, CiFailureRun):
        raise ValueError(f"expected CiFailureRun instance, got {type(item).__name__}")
    return CiFailureRun(
        run_id=item.run_id,
        case=clone_case(item.case),
        category=item.category,
        pipeline_criticality=float(item.pipeline_criticality),
        timed_out=item.timed_out,
    )


def _build_ci_run_archetype(
    rng: random.Random,
    run_id: str,
    archetype: str,
) -> CiFailureRun:
    truth, wrong, alt, alt2 = pick_distinct_labels(rng, FAILURE_BUCKETS, 4)

    if archetype == "infra_no_verifier":
        category = "infra_runner" if rng.random() < 0.7 else "deploy_smoke"
        r0 = make_ballot_from_counts(rng, [(truth, 3), (wrong, 2)])
        r1 = make_ballot_from_counts(rng, [(wrong, 4), (truth, 1)])
        r2 = wrong * PANEL
        r3 = wrong * PANEL
        rounds: tuple[str, ...] = (r0, r1, r2, r3)
        verifier = False
        timed_out = False
    elif archetype == "strong_herd_flip":
        category = rng.choice(("build_compile", "unit_suite", "deploy_smoke"))
        r0 = make_ballot_from_counts(rng, [(truth, 4), (wrong, 1)])
        r1 = make_ballot_from_counts(rng, [(wrong, 3), (truth, 2)])
        r2 = make_ballot_from_counts(rng, [(wrong, 4), (truth, 1)])
        r3 = wrong * PANEL
        rounds = (r0, r1, r2, r3)
        verifier = True
        timed_out = False
    elif archetype == "verified_split_r1":
        category = rng.choice(("unit_suite", "integration_e2e", "build_compile"))
        r0 = make_ballot_from_counts(rng, [(wrong, 2), (alt, 2), (truth, 1)])
        r1 = make_ballot_from_counts(rng, [(truth, 4), (wrong, 1)])
        if rng.random() < 0.5:
            r2 = make_ballot_from_counts(rng, [(wrong, 3), (truth, 2)])
            r3 = wrong * PANEL
        else:
            r2 = truth * PANEL
            r3 = truth * PANEL
        rounds = (r0, r1, r2, r3)
        verifier = True
        timed_out = False
    elif archetype == "verified_narrow_3_2":
        category = rng.choice(("integration_e2e", "unit_suite"))
        r0 = make_ballot_from_counts(rng, [(wrong, 3), (truth, 2)])
        r1 = make_ballot_from_counts(rng, [(truth, 4), (wrong, 1)])
        r2 = truth * PANEL
        r3 = truth * PANEL
        rounds = (r0, r1, r2, r3)
        verifier = True
        timed_out = False
    elif archetype == "late_r2_recovery":
        category = rng.choice(("integration_e2e", "deploy_smoke"))
        r0 = make_ballot_from_counts(rng, [(wrong, 2), (alt, 2), (truth, 1)])
        r1 = make_ballot_from_counts(rng, [(truth, 3), (wrong, 2)])
        r2 = make_ballot_from_counts(rng, [(truth, 4), (wrong, 1)])
        r3 = truth * PANEL
        rounds = (r0, r1, r2, r3)
        verifier = True
        timed_out = False
    elif archetype == "late_r3_recovery":
        category = rng.choice(("deploy_smoke", "build_compile"))
        r0 = make_ballot_from_counts(rng, [(wrong, 2), (alt, 2), (truth, 1)])
        r1 = make_ballot_from_counts(rng, [(wrong, 3), (truth, 2)])
        r2 = make_ballot_from_counts(rng, [(wrong, 3), (truth, 2)])
        r3 = make_ballot_from_counts(rng, [(truth, 4), (wrong, 1)])
        rounds = (r0, r1, r2, r3)
        verifier = True
        timed_out = False
    elif archetype == "timeout_r1_exhausted":
        category = rng.choice(("integration_e2e", "infra_runner"))
        r0 = make_ballot_from_counts(rng, [(truth, 2), (wrong, 1), (alt, 1), (alt2, 1)])
        rounds = (r0,)
        verifier = True
        timed_out = True
    elif archetype == "timeout_r2_exhausted":
        category = rng.choice(("integration_e2e", "deploy_smoke"))
        r0 = make_ballot_from_counts(rng, [(wrong, 2), (alt, 2), (truth, 1)])
        r1 = make_ballot_from_counts(rng, [(truth, 3), (wrong, 2)])
        rounds = (r0, r1)
        verifier = True
        timed_out = True
    elif archetype == "stable_error":
        category = rng.choice(CI_CATEGORIES)
        r0 = make_ballot_from_counts(rng, [(wrong, 4), (truth, 1)])
        r1 = make_ballot_from_counts(rng, [(truth, 3), (wrong, 2)])
        r2 = truth * PANEL
        r3 = truth * PANEL
        rounds = (r0, r1, r2, r3)
        verifier = True
        timed_out = False
    else:
        raise ValueError(f"unknown archetype: {archetype!r}")

    base_crit = CATEGORY_BASE_CRITICALITY[category]
    criticality = round(max(0.5, min(5.0, base_crit + rng.uniform(-0.45, 0.45))), 4)
    case = Case(run_id, Trace(rounds, verifier), truth)
    return CiFailureRun(
        run_id=run_id,
        case=case,
        category=category,
        pipeline_criticality=criticality,
        timed_out=timed_out,
    )


def _ci_schedule(size: int, rng: random.Random) -> list[str]:
    archetypes = (
        "strong_herd_flip",
        "verified_split_r1",
        "verified_narrow_3_2",
        "infra_no_verifier",
        "late_r2_recovery",
        "late_r3_recovery",
        "timeout_r1_exhausted",
        "timeout_r2_exhausted",
        "stable_error",
    )
    weights = (20, 20, 14, 14, 10, 6, 6, 5, 5)
    if size <= len(archetypes):
        items = rng.choices(archetypes, weights=weights, k=size)
    else:
        items = list(archetypes) + rng.choices(
            archetypes, weights=weights, k=size - len(archetypes)
        )
    rng.shuffle(items)
    return items


def build_ci_flaky_dataset(
    seed: int = 42,
    validation_size: int = 24,
    test_size: int = 50,
) -> tuple[tuple[CiFailureRun, ...], tuple[CiFailureRun, ...]]:
    """Deterministically build held-out validation and test CI failure datasets."""
    require_int(seed, "seed")
    require_int(validation_size, "validation_size", minimum=1)
    require_int(test_size, "test_size", minimum=1)

    rng = random.Random(seed)
    val_archetypes = _ci_schedule(validation_size, rng)
    test_archetypes = _ci_schedule(test_size, rng)

    validation = tuple(
        _build_ci_run_archetype(rng, f"val-ci-{idx + 1:03d}", arch)
        for idx, arch in enumerate(val_archetypes)
    )
    test = tuple(
        _build_ci_run_archetype(rng, f"test-ci-{idx + 1:03d}", arch)
        for idx, arch in enumerate(test_archetypes)
    )
    return validation, test


def compute_category_flip_exposure(
    *,
    mean_criticality: float,
    fixed_flip_rate: float,
    unverified_rate: float,
    timeout_rate: float,
    flips_shielded: int,
) -> float:
    """Compute domain harmful-flip exposure score for ranking CI failure categories."""
    mc = require_float(mean_criticality, "mean_criticality", exclusive_min=0.0, maximum=10.0)
    ffr = require_float(fixed_flip_rate, "fixed_flip_rate", minimum=0.0, maximum=1.0)
    ur = require_float(unverified_rate, "unverified_rate", minimum=0.0, maximum=1.0)
    tr = require_float(timeout_rate, "timeout_rate", minimum=0.0, maximum=1.0)
    fs = require_int(flips_shielded, "flips_shielded")
    return round(
        math.fsum(
            [
                mc * (1.0 + 4.0 * ffr),
                2.0 * ur,
                1.5 * tr,
                0.5 * float(max(0, fs)),
            ]
        ),
        6,
    )


def compute_run_exposure(
    run: CiFailureRun,
    fixed_harmful_flip: bool,
    selective_reason: str,
) -> float:
    """Compute per-run harmful-flip and operational triage exposure score."""
    if not isinstance(run, CiFailureRun):
        raise ValueError(f"run must be a CiFailureRun instance, got {type(run).__name__}")
    crit = require_float(
        run.pipeline_criticality,
        "pipeline_criticality",
        exclusive_min=0.0,
        maximum=10.0,
    )
    require_bool(fixed_harmful_flip, "fixed_harmful_flip")
    require_nonempty_str(selective_reason, "selective_reason")
    if selective_reason not in CANONICAL_REASONS:
        raise ValueError(
            f"selective_reason must be one of {CANONICAL_REASONS}, got {selective_reason!r}"
        )
    return round(
        math.fsum(
            [
                crit,
                3.0 if fixed_harmful_flip else 0.0,
                1.5 if selective_reason == "no verifier" else 0.0,
                1.2 if selective_reason == "trace exhausted" else 0.0,
                0.8 if selective_reason == "round limit" else 0.0,
            ]
        ),
        6,
    )


def run_ci_flaky_triage(
    validation: tuple[CiFailureRun, ...] | list[CiFailureRun] | None = None,
    test: tuple[CiFailureRun, ...] | list[CiFailureRun] | None = None,
    *,
    seed: int = 42,
    limits: tuple[int, ...] | list[int] = (0, 1, 2, 3),
    default_limit: int = 2,
) -> dict[str, Any]:
    """Sweep revision limits, track stopping reasons, and rank harmful-flip exposure."""
    require_int(seed, "seed")
    raw_limits = require_sequence(limits, "limits")
    validated_limits = tuple(require_int(lim, "limit", minimum=0) for lim in raw_limits)
    if len(set(validated_limits)) != len(validated_limits):
        raise ValueError("limits must not contain duplicates")
    require_int(default_limit, "default_limit", minimum=0)
    if default_limit not in validated_limits:
        raise ValueError(
            f"default_limit ({default_limit}) must be included in limits {validated_limits}"
        )

    if (validation is None) != (test is None):
        raise ValueError("validation and test must either both be provided or both be None")

    if validation is None and test is None:
        val_runs, test_runs = build_ci_flaky_dataset(seed=seed)
    else:
        raw_val = require_sequence(validation, "validation")
        raw_test = require_sequence(test, "test")
        val_runs = tuple(_clone_run(item) for item in raw_val)
        test_runs = tuple(_clone_run(item) for item in raw_test)

    validate_disjoint_ids(
        tuple(r.run_id for r in val_runs),
        tuple(r.run_id for r in test_runs),
        "validation",
        "test",
    )

    val_cases = tuple(r.case for r in val_runs)
    test_cases = tuple(r.case for r in test_runs)

    limit_sweep: list[dict[str, Any]] = []
    default_snapshot: dict[str, Any] | None = None
    default_results: dict[str, Any] | None = None
    default_selected: int | None = None

    for lim in validated_limits:
        selected, cal_scores, results = benchmark(val_cases, test_cases, limit=lim)
        no_verifier_decisions = run_verifier_disabled_ablation(
            test_cases, limit=lim, threshold=selected
        )
        ungated_decisions = run_ungated_selective_ablation(
            test_cases, limit=lim, threshold=selected
        )
        vote_score = score(test_cases, results["vote"])
        fixed_score = score(test_cases, results["fixed"])
        selective_score = score(test_cases, results["selective"])
        no_verifier_score = score(test_cases, no_verifier_decisions)
        ungated_score = score(test_cases, ungated_decisions)
        oracle_score = score(test_cases, results["oracle-only"])

        calls_saved = fixed_score.calls - selective_score.calls
        entry = {
            "limit": lim,
            "selected_threshold": selected,
            "calibration": {
                name: {
                    "threshold": p,
                    **score_to_dict(cal_scores[p]),
                    "selected": p == selected,
                }
                for name, p in THRESHOLDS.items()
            },
            "policies": {
                "vote": {**score_to_dict(vote_score), "diagnostic_only": False},
                "fixed": {**score_to_dict(fixed_score), "diagnostic_only": False},
                "selective": {**score_to_dict(selective_score), "diagnostic_only": False},
                "selective_no_verifier": {
                    **score_to_dict(no_verifier_score),
                    "diagnostic_only": False,
                },
                "selective_ungated": {
                    **score_to_dict(ungated_score),
                    "diagnostic_only": False,
                },
                "oracle-only": {**score_to_dict(oracle_score), "diagnostic_only": True},
            },
            "stopping_reasons": {
                "vote": reason_distribution(results["vote"]),
                "fixed": reason_distribution(results["fixed"]),
                "selective": reason_distribution(results["selective"]),
                "selective_no_verifier": reason_distribution(no_verifier_decisions),
                "selective_ungated": reason_distribution(ungated_decisions),
            },
            "calls_saved_vs_fixed": calls_saved,
            "call_reduction_pct": round(
                safe_ratio(max(0, calls_saved), fixed_score.calls) * 100.0,
                4,
            ),
            "harmful_flips_avoided_vs_fixed": (
                fixed_score.harmful_flips - selective_score.harmful_flips
            ),
            "harmful_flips_avoided_vs_ungated": (
                ungated_score.harmful_flips - selective_score.harmful_flips
            ),
            "accuracy_gain_vs_vote": round(
                selective_score.accuracy - vote_score.accuracy, 6
            ),
            "accuracy_gain_vs_fixed": round(
                selective_score.accuracy - fixed_score.accuracy, 6
            ),
            "accuracy_gain_vs_no_verifier": round(
                selective_score.accuracy - no_verifier_score.accuracy, 6
            ),
            "accuracy_gain_vs_ungated": round(
                selective_score.accuracy - ungated_score.accuracy, 6
            ),
            "oracle_accuracy_headroom": round(
                max(0.0, oracle_score.accuracy - selective_score.accuracy), 6
            ),
        }
        limit_sweep.append(entry)
        if lim == default_limit:
            default_snapshot = deep_copy_json(entry)
            default_results = results
            default_selected = selected

    assert default_snapshot is not None
    assert default_results is not None
    assert default_selected is not None

    leakage_report = verify_label_non_leakage(
        val_cases, test_cases, default_limit, default_selected, default_results
    )

    # Aggregate category harmful-flip exposure at default_limit
    by_category: dict[str, list[tuple[CiFailureRun, Any, Any]]] = {}
    run_ranking_rows: list[dict[str, Any]] = []
    for run, fixed_dec, sel_dec in zip(
        test_runs, default_results["fixed"], default_results["selective"]
    ):
        by_category.setdefault(run.category, []).append((run, fixed_dec, sel_dec))
        initial_correct = tally(run.case.trace.rounds[0])[0] == run.case.truth
        fixed_harmful = initial_correct and (fixed_dec.answer != run.case.truth)
        selective_harmful = initial_correct and (sel_dec.answer != run.case.truth)
        run_exposure = compute_run_exposure(run, fixed_harmful, sel_dec.reason)
        run_ranking_rows.append(
            {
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
                "run_exposure": run_exposure,
            }
        )

    category_rows: list[dict[str, Any]] = []
    for category in sorted(by_category):
        items = by_category[category]
        count = len(items)
        fixed_flips = 0
        selective_flips = 0
        timeouts = 0
        unverified = 0
        criticalities: list[float] = []
        for run, fixed_dec, sel_dec in items:
            initial_correct = tally(run.case.trace.rounds[0])[0] == run.case.truth
            if initial_correct and fixed_dec.answer != run.case.truth:
                fixed_flips += 1
            if initial_correct and sel_dec.answer != run.case.truth:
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
        exposure = compute_category_flip_exposure(
            mean_criticality=raw_mean_crit,
            fixed_flip_rate=fixed_flip_rate,
            unverified_rate=unverified_rate,
            timeout_rate=timeout_rate,
            flips_shielded=flips_shielded,
        )
        category_rows.append(
            {
                "category": category,
                "run_count": count,
                "mean_criticality": round(raw_mean_crit, 6),
                "fixed_harmful_flips": fixed_flips,
                "selective_harmful_flips": selective_flips,
                "flips_shielded": flips_shielded,
                "trace_exhausted_count": timeouts,
                "unverified_count": unverified,
                "harmful_flip_exposure": exposure,
            }
        )

    category_risk_ranking = sorted(
        category_rows,
        key=lambda row: (-row["harmful_flip_exposure"], row["category"]),
    )
    run_exposure_ranking = sorted(
        run_ranking_rows,
        key=lambda row: (-row["run_exposure"], row["run_id"]),
    )

    payload = {
        "slug": "ci_flaky_triage",
        "title": "CI Failure Triage with Round-Limit Sweep & Timeout Handling",
        "seed": seed,
        "limits": list(validated_limits),
        "default_limit": default_limit,
        "validation_count": len(val_cases),
        "test_count": len(test_cases),
        "timed_out_count": sum(1 for r in test_runs if r.timed_out),
        "default_summary": deep_copy_json(default_snapshot),
        "limit_sweep": limit_sweep,
        "category_risk_ranking": category_risk_ranking,
        "run_exposure_ranking": run_exposure_ranking,
        "label_leakage_check": leakage_report,
    }
    return deep_copy_json(payload)
