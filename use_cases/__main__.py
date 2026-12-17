"""CLI entrypoint for running all practical selective-debate use cases."""

import argparse
import json
from typing import Any

from ._validation import require_int
from .ci_flaky_triage import run_ci_flaky_triage
from .clinical_triage_routing import run_clinical_triage_routing
from .compliance_queue_audit import run_compliance_queue_audit
from . import USE_CASE_REGISTRY


def run_all_use_cases(seed: int = 42) -> dict[str, Any]:
    """Run all three operational use cases with a shared deterministic seed."""
    require_int(seed, "seed")
    clinical = run_clinical_triage_routing(seed=seed)
    ci = run_ci_flaky_triage(seed=seed)
    compliance = run_compliance_queue_audit(seed=seed)

    ci_default = ci["default_summary"]
    items = [
        {
            "slug": USE_CASE_REGISTRY[0]["slug"],
            "title": USE_CASE_REGISTRY[0]["title"],
            "summary": USE_CASE_REGISTRY[0]["summary"],
            "metrics": {
                "selected_threshold": clinical["selected_threshold"],
                "selective_accuracy": clinical["policies"]["selective"]["accuracy"],
                "vote_accuracy": clinical["policies"]["vote"]["accuracy"],
                "fixed_accuracy": clinical["policies"]["fixed"]["accuracy"],
                "no_verifier_accuracy": clinical["policies"]["selective_no_verifier"]["accuracy"],
                "ungated_accuracy": clinical["policies"]["selective_ungated"]["accuracy"],
                "oracle_accuracy": clinical["policies"]["oracle-only"]["accuracy"],
                "calls_saved_vs_fixed": clinical["operational_impact"]["calls_saved_vs_fixed"],
                "call_reduction_pct": clinical["operational_impact"]["call_reduction_pct"],
                "harmful_flips_avoided": clinical["operational_impact"]["harmful_flips_avoided_vs_fixed"],
                "top_escalated_encounter": clinical["escalation_ranking"][0]["encounter_id"],
            },
            "result": clinical,
        },
        {
            "slug": USE_CASE_REGISTRY[1]["slug"],
            "title": USE_CASE_REGISTRY[1]["title"],
            "summary": USE_CASE_REGISTRY[1]["summary"],
            "metrics": {
                "default_limit": ci["default_limit"],
                "selected_threshold": ci_default["selected_threshold"],
                "selective_accuracy": ci_default["policies"]["selective"]["accuracy"],
                "vote_accuracy": ci_default["policies"]["vote"]["accuracy"],
                "fixed_accuracy": ci_default["policies"]["fixed"]["accuracy"],
                "no_verifier_accuracy": ci_default["policies"]["selective_no_verifier"]["accuracy"],
                "ungated_accuracy": ci_default["policies"]["selective_ungated"]["accuracy"],
                "oracle_accuracy": ci_default["policies"]["oracle-only"]["accuracy"],
                "calls_saved_vs_fixed": ci_default["calls_saved_vs_fixed"],
                "call_reduction_pct": ci_default["call_reduction_pct"],
                "harmful_flips_avoided": ci_default["harmful_flips_avoided_vs_fixed"],
                "top_risk_category": ci["category_risk_ranking"][0]["category"],
            },
            "result": ci,
        },
        {
            "slug": USE_CASE_REGISTRY[2]["slug"],
            "title": USE_CASE_REGISTRY[2]["title"],
            "summary": USE_CASE_REGISTRY[2]["summary"],
            "metrics": {
                "queue_count": compliance["queue_count"],
                "selective_accuracy": compliance["portfolio_policies"]["selective"]["accuracy"],
                "vote_accuracy": compliance["portfolio_policies"]["vote"]["accuracy"],
                "fixed_accuracy": compliance["portfolio_policies"]["fixed"]["accuracy"],
                "no_verifier_accuracy": compliance["portfolio_policies"]["selective_no_verifier"]["accuracy"],
                "ungated_accuracy": compliance["portfolio_policies"]["selective_ungated"]["accuracy"],
                "oracle_accuracy": compliance["portfolio_policies"]["oracle-only"]["accuracy"],
                "total_calls_saved_vs_fixed": compliance["portfolio_impact"]["total_calls_saved_vs_fixed"],
                "call_reduction_pct": compliance["portfolio_impact"]["call_reduction_pct"],
                "harmful_flips_avoided": compliance["portfolio_impact"]["total_harmful_flips_avoided_vs_fixed"],
                "queues_selective_within_budget": compliance["portfolio_impact"]["queues_selective_within_budget"],
                "top_priority_queue": compliance["queue_governance_ranking"][0]["queue_id"],
            },
            "result": compliance,
        },
    ]
    return {"use_cases": items}


def _format_human_summary(report: dict[str, Any]) -> str:
    lines: list[str] = ["Selective Debate Practical Use Cases", "=" * 36]
    for entry in report["use_cases"]:
        m = entry["metrics"]
        lines.append(f"\n[{entry['slug']}] {entry['title']}")
        lines.append(f"  {entry['summary']}")
        lines.append(
            f"  Accuracy: selective={m['selective_accuracy']:.1%}  "
            f"vote={m['vote_accuracy']:.1%}  fixed={m['fixed_accuracy']:.1%}  "
            f"ungated={m['ungated_accuracy']:.1%}  "
            f"no_verifier={m['no_verifier_accuracy']:.1%}  "
            f"oracle={m['oracle_accuracy']:.1%}"
        )
        calls_saved = m.get("calls_saved_vs_fixed", m.get("total_calls_saved_vs_fixed", 0))
        lines.append(
            f"  Efficiency: {calls_saved} calls saved ({m['call_reduction_pct']:.1f}% vs fixed), "
            f"{m['harmful_flips_avoided']} harmful flips avoided"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run practical selective-debate operational use cases"
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="emit structured JSON output",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="deterministic random seed (integer)",
    )
    args = parser.parse_args(argv)
    try:
        report = run_all_use_cases(seed=args.seed)
    except ValueError as exc:
        parser.error(str(exc))

    if args.as_json:
        print(json.dumps(report, indent=2))
    else:
        print(_format_human_summary(report))


if __name__ == "__main__":
    main()
