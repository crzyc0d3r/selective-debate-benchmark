"""Shared input validation, determinism, and isolation helpers for use cases."""

from collections.abc import Mapping
import copy
import math
import random
from typing import Any

from debate.benchmark import Case, Score, benchmark
from debate.policies import Decision, PANEL, THRESHOLDS, Trace, replay

CANONICAL_REASONS: tuple[str, ...] = (
    "initial vote",
    "consensus",
    "no verifier",
    "round limit",
    "trace exhausted",
)


def require_int(
    value: Any,
    name: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    """Validate that value is an int (excluding bool) within optional bounds."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value}")
    return value


def require_float(
    value: Any,
    name: str,
    *,
    minimum: float | None = None,
    exclusive_min: float | None = None,
    maximum: float | None = None,
) -> float:
    """Validate that value is a finite real number (excluding bool) within bounds."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if exclusive_min is not None and result <= exclusive_min:
        raise ValueError(f"{name} must be > {exclusive_min}, got {result}")
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {result}")
    if maximum is not None and result > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {result}")
    return result


def require_bool(value: Any, name: str) -> bool:
    """Validate that value is strictly a bool."""
    if type(value) is not bool:
        raise ValueError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def require_nonempty_str(value: Any, name: str) -> str:
    """Validate that value is a non-blank string without control characters."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    if any(ord(ch) < 32 for ch in value):
        raise ValueError(f"{name} must not contain control characters")
    return value


def require_sequence(
    value: Any,
    name: str,
    *,
    allow_empty: bool = False,
) -> tuple[Any, ...]:
    """Validate a list or tuple sequence, rejecting mappings, strings, bytes, and ranges."""
    if (
        value is None
        or isinstance(value, (Mapping, str, bytes, bytearray, range))
        or not isinstance(value, (list, tuple))
    ):
        raise ValueError(f"{name} must be a list or tuple, got {type(value).__name__}")
    items = tuple(value)
    if not allow_empty and not items:
        raise ValueError(f"{name} must be nonempty")
    return items


def validate_unique_ids(ids: tuple[str, ...], label: str) -> None:
    """Ensure all string identifiers are nonempty and unique."""
    seen: set[str] = set()
    for item_id in ids:
        require_nonempty_str(item_id, f"{label} ID")
        if item_id in seen:
            raise ValueError(f"duplicate {label} ID: {item_id!r}")
        seen.add(item_id)


def validate_disjoint_ids(
    left_ids: tuple[str, ...],
    right_ids: tuple[str, ...],
    left_name: str = "validation",
    right_name: str = "test",
) -> None:
    """Ensure IDs are unique within each split and disjoint across splits."""
    validate_unique_ids(left_ids, left_name)
    validate_unique_ids(right_ids, right_name)
    overlap = sorted(set(left_ids) & set(right_ids))
    if overlap:
        raise ValueError(
            f"{left_name} and {right_name} IDs must be disjoint; overlap: {overlap[:3]}"
        )


def clone_case(case: Case) -> Case:
    """Validate and return a fresh Case instance with fresh Trace tuple."""
    if not isinstance(case, Case):
        raise ValueError(f"expected Case instance, got {type(case).__name__}")
    fresh_trace = Trace(tuple(case.trace.rounds), case.trace.verifier)
    return Case(case.key, fresh_trace, case.truth)


def clamp_unit(value: float) -> float:
    """Clamp a finite floating-point rate into [0.0, 1.0]."""
    if not math.isfinite(value):
        raise ValueError(f"rate must be finite, got {value!r}")
    return min(1.0, max(0.0, float(value)))


def safe_ratio(numerator: float, denominator: float) -> float:
    """Compute a clamped ratio in [0.0, 1.0] safely."""
    if denominator <= 0.0:
        return 0.0
    return clamp_unit(float(numerator) / float(denominator))


def mean_float(values: tuple[float, ...] | list[float]) -> float:
    """Compute an accurate floating-point mean via math.fsum."""
    if not values:
        return 0.0
    return math.fsum(float(v) for v in values) / len(values)


def score_to_dict(metric: Score) -> dict[str, Any]:
    """Serialize a debate.benchmark.Score to a fresh JSON-safe dict."""
    return {
        "correct": metric.correct,
        "total": metric.total,
        "accuracy": round(clamp_unit(metric.accuracy), 6),
        "corrections": metric.corrections,
        "harmful_flips": metric.harmful_flips,
        "calls": metric.calls,
    }


def reason_distribution(decisions: tuple[Decision, ...]) -> dict[str, int]:
    """Return stopping-reason counts in canonical deterministic key order."""
    counts = {reason: 0 for reason in CANONICAL_REASONS}
    for decision in decisions:
        counts[decision.reason] = counts.get(decision.reason, 0) + 1
    return counts


def run_verifier_disabled_ablation(
    cases: tuple[Case, ...],
    limit: int,
    threshold: int,
) -> tuple[Decision, ...]:
    """Replay selective policy with verifier forced False on every case."""
    case_seq = require_sequence(cases, "cases")
    for item in case_seq:
        if not isinstance(item, Case):
            raise ValueError(f"cases must contain only Case instances, got {type(item).__name__}")
    require_int(limit, "limit", minimum=0)
    if type(threshold) is not int or threshold not in THRESHOLDS.values():
        raise ValueError("threshold must be 3, 4, or 5")
    return tuple(
        replay(Trace(case.trace.rounds, False), "selective", limit, threshold)
        for case in case_seq
    )


def run_ungated_selective_ablation(
    cases: tuple[Case, ...],
    limit: int,
    threshold: int,
) -> tuple[Decision, ...]:
    """Controlled test-split ablation forcing verifier=True at fixed verifier-calibrated P."""
    case_seq = require_sequence(cases, "cases")
    for item in case_seq:
        if not isinstance(item, Case):
            raise ValueError(f"cases must contain only Case instances, got {type(item).__name__}")
    require_int(limit, "limit", minimum=0)
    if type(threshold) is not int or threshold not in THRESHOLDS.values():
        raise ValueError("threshold must be 3, 4, or 5")
    return tuple(
        replay(Trace(case.trace.rounds, True), "selective", limit, threshold)
        for case in case_seq
    )


def perturb_truth(truth: str) -> str:
    """Return a deterministic uppercase A-Z label strictly different from truth."""
    offset = (ord(truth) - ord("A") + 1) % 26
    return chr(ord("A") + offset)


def verify_label_non_leakage(
    validation: tuple[Case, ...],
    test: tuple[Case, ...],
    limit: int,
    baseline_selected: int,
    baseline_results: Mapping[str, tuple[Decision, ...]],
) -> dict[str, Any]:
    """Verify that test labels never affect calibration or normal policy decisions."""
    perturbed_test = tuple(
        Case(c.key, Trace(tuple(c.trace.rounds), c.trace.verifier), perturb_truth(c.truth))
        for c in test
    )
    perturbed_selected, _, perturbed_results = benchmark(validation, perturbed_test, limit)
    if perturbed_selected != baseline_selected:
        raise RuntimeError(
            f"label leakage detected: threshold shifted from {baseline_selected} to {perturbed_selected}"
        )
    for policy in ("vote", "fixed", "selective"):
        if baseline_results.get(policy) != perturbed_results.get(policy):
            raise RuntimeError(
                f"label leakage detected: policy {policy!r} changed under test-label perturbation"
            )
    # Confirm replay strictly rejects oracle-only so diagnostic never leaks into normal policies
    try:
        replay(test[0].trace, "oracle-only", limit, baseline_selected)
    except ValueError:
        oracle_rejected_by_replay = True
    else:
        raise RuntimeError("oracle isolation violated: replay accepted 'oracle-only'")

    oracle_changed = baseline_results.get("oracle-only") != perturbed_results.get("oracle-only")
    return {
        "verified": True,
        "normal_policies_invariant": True,
        "oracle_rejected_by_replay": oracle_rejected_by_replay,
        "oracle_sensitive_to_truth": oracle_changed,
        "perturbed_cases_checked": len(test),
    }


def make_ballot_from_counts(
    rng: random.Random,
    counts: list[tuple[str, int]],
) -> str:
    """Build a 5-seat ballot with exact label counts in deterministic shuffled seat order."""
    seats: list[str] = []
    for label, count in counts:
        seats.extend([label] * count)
    if len(seats) != PANEL:
        raise ValueError(f"ballot must have {PANEL} seats, got {len(seats)}")
    rng.shuffle(seats)
    return "".join(seats)


def pick_distinct_labels(
    rng: random.Random,
    alphabet: tuple[str, ...],
    count: int = 3,
) -> tuple[str, ...]:
    """Pick distinct labels deterministically from an ordered alphabet."""
    return tuple(rng.sample(alphabet, count))


def deep_copy_json(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a defensive deep copy of a JSON-serializable result mapping."""
    return copy.deepcopy(payload)
