"""Offline benchmarks and independent oracle verifiers for selective-debate use cases."""

from .bench_use_cases import (
    independent_plurality,
    independent_replay_decision,
    run_benchmarks,
    run_direct_selective_baseline,
    run_fixed_debate_baseline,
    run_no_verifier_baseline,
    run_ungated_selective_baseline,
    run_vote_only_baseline,
    verify_calibration_and_non_leakage,
    verify_policy_score_dict,
    verify_replay_invariants,
    verify_use_case_oracle,
)

__all__ = [
    "independent_plurality",
    "independent_replay_decision",
    "run_benchmarks",
    "run_direct_selective_baseline",
    "run_fixed_debate_baseline",
    "run_no_verifier_baseline",
    "run_ungated_selective_baseline",
    "run_vote_only_baseline",
    "verify_calibration_and_non_leakage",
    "verify_policy_score_dict",
    "verify_replay_invariants",
    "verify_use_case_oracle",
]
