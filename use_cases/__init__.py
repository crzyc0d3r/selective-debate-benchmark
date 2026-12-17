"""Practical operational use cases built on the selective debate replay engine."""

from .ci_flaky_triage import (
    CiFailureRun,
    build_ci_flaky_dataset,
    compute_category_flip_exposure,
    compute_run_exposure,
    run_ci_flaky_triage,
)
from .clinical_triage_routing import (
    ClinicalEncounter,
    build_clinical_triage_dataset,
    compute_escalation_score,
    run_clinical_triage_routing,
)
from .compliance_queue_audit import (
    ComplianceQueueSpec,
    build_compliance_queues,
    compute_governance_priority,
    run_compliance_queue_audit,
)

USE_CASE_REGISTRY: tuple[dict[str, str], ...] = (
    {
        "slug": "clinical_triage_routing",
        "title": "Clinical Triage & Lab-Verifier Gate Routing",
        "summary": (
            "Calibrates selective stopping on five-agent emergency triage traces, "
            "gates revision rounds on structured lab panels, verifies test-label "
            "non-leakage, and ranks encounters by clinician escalation risk."
        ),
        "module": "use_cases/clinical_triage_routing.py",
    },
    {
        "slug": "ci_flaky_triage",
        "title": "CI Failure Triage with Round-Limit Sweep & Timeout Handling",
        "summary": (
            "Sweeps revision-round caps across reproducible CI suites, unverified "
            "infra outages, and timed-out truncated traces, auditing stopping "
            "reasons and ranking failure categories by harmful-flip exposure."
        ),
        "module": "use_cases/ci_flaky_triage.py",
    },
    {
        "slug": "compliance_queue_audit",
        "title": "Multi-Queue Compliance Governance & Call-Budget Calibration",
        "summary": (
            "Calibrates and audits heterogeneous compliance review queues against "
            "per-queue call budgets and accuracy SLAs across P=3, 4, and 5, "
            "ranking queues by compliance governance priority."
        ),
        "module": "use_cases/compliance_queue_audit.py",
    },
)

__all__ = [
    "CiFailureRun",
    "ClinicalEncounter",
    "ComplianceQueueSpec",
    "USE_CASE_REGISTRY",
    "build_ci_flaky_dataset",
    "build_clinical_triage_dataset",
    "build_compliance_queues",
    "compute_category_flip_exposure",
    "compute_escalation_score",
    "compute_governance_priority",
    "compute_run_exposure",
    "run_ci_flaky_triage",
    "run_clinical_triage_routing",
    "run_compliance_queue_audit",
]
