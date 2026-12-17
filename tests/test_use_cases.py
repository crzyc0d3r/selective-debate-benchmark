"""Comprehensive unit tests for practical use cases, benchmarks, and edge-case fixes."""

from dataclasses import replace
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import tracemalloc
import unittest
import xml.etree.ElementTree as ET

from benchmarks.bench_use_cases import (
    _measure_memory_bytes,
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
from debate.benchmark import Case, Score, benchmark, calibrate, read_cases, score
from debate.policies import Decision, PANEL, Trace, oracle_only, replay, tally
from use_cases._validation import verify_label_non_leakage
from use_cases.ci_flaky_triage import (
    CiFailureRun,
    build_ci_flaky_dataset,
    compute_category_flip_exposure,
    compute_run_exposure,
    run_ci_flaky_triage,
)
from use_cases.clinical_triage_routing import (
    ACUITY_CLUSTER_POOLS,
    ClinicalEncounter,
    build_clinical_triage_dataset,
    compute_escalation_score,
    run_clinical_triage_routing,
)
from use_cases.compliance_queue_audit import (
    ComplianceQueueSpec,
    build_compliance_queues,
    compute_governance_priority,
    run_compliance_queue_audit,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SVG_PATH = REPO_ROOT / "docs" / "architecture.svg"


def _clean_env(hash_seed: str | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if hash_seed is not None:
        env["PYTHONHASHSEED"] = hash_seed
    return env


class PreExistingFixesRegressionTests(unittest.TestCase):
    def test_architecture_svg_validity_and_dark_mode_media_query(self):
        text = SVG_PATH.read_text(encoding="utf-8")
        root = ET.fromstring(text)
        self.assertIn("viewBox", root.attrib)
        titles = [el for el in root.iter() if el.tag.endswith("title")]
        self.assertTrue(titles and (titles[0].text or "").strip())
        self.assertIn("@media (prefers-color-scheme: dark)", text)
        self.assertNotIn("@media (prefers-color-scheme:dark)", text)
        lowered = text.lower()
        self.assertNotIn("<script", lowered)
        self.assertNotIn("<foreignobject", lowered)
        for el in root.iter():
            for attr in el.attrib:
                self.assertFalse(attr.lower().startswith("on"), f"unexpected event attr {attr}")

    def test_policies_edge_validation(self):
        valid_trace = Trace(("AAABB", "AAAAB"), True)
        with self.assertRaises(ValueError):
            oracle_only("not-a-trace", "A")  # type: ignore[arg-type]
        for bad_truth in ("", "a", "AB", "1", None, True):
            with self.assertRaises(ValueError):
                oracle_only(valid_trace, bad_truth)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            oracle_only(valid_trace, "A", limit=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            replay("not-a-trace", "vote")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            replay(valid_trace, "fixed", limit=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            replay(valid_trace, "selective", threshold=True)  # type: ignore[arg-type]
        for bad_ballot in ("", "ABCD", "abcde", "12345", None):
            with self.assertRaises(ValueError):
                tally(bad_ballot)  # type: ignore[arg-type]
        # Decision post-init validation
        for bad_ans in ("", "a", "AB", "1", None, True):
            with self.assertRaises(ValueError):
                Decision(bad_ans, 0, 5, "consensus")  # type: ignore[arg-type]
        for bad_int in (-1, True, False, 1.5, None):
            with self.assertRaises(ValueError):
                Decision("A", bad_int, 5, "consensus")  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                Decision("A", 0, bad_int, "consensus")  # type: ignore[arg-type]
        for bad_reason in ("", "   ", None, 123):
            with self.assertRaises(ValueError):
                Decision("A", 0, 5, bad_reason)  # type: ignore[arg-type]

    def test_benchmark_edge_validation(self):
        valid_trace = Trace(("AAABB", "AAAAB"), True)
        c1 = Case("c1", valid_trace, "A")
        c2 = Case("c2", valid_trace, "A")

        with self.assertRaises(ValueError):
            Case("bad-trace", "not-a-trace", "A")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            Score(0, 0, 0, 0, 0)
        with self.assertRaises(ValueError):
            Score(2, 1, 0, 0, 5)
        with self.assertRaises(ValueError):
            Score(True, 1, 0, 0, 5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            Score(1, 1, 0, 0, -5)
        with self.assertRaises(ValueError):
            Score(0, 1, 1, 0, 5)  # corrections > correct
        with self.assertRaises(ValueError):
            Score(1, 1, 0, 1, 5)  # harmful_flips > total - correct
        with self.assertRaises(ValueError):
            Score(2, 4, 3, 0, 10)  # corrections > correct
        with self.assertRaises(ValueError):
            Score(2, 4, 0, 3, 10)  # harmful_flips > total - correct
        with self.assertRaises(ValueError):
            calibrate((), 2)
        with self.assertRaises(ValueError):
            calibrate({"a": c1}, 2)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            calibrate((c1,), True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            calibrate((c1, c1), 2)
        with self.assertRaises(ValueError):
            benchmark((c1,), (c2,), limit=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            score({"c1": c1}, (Decision("A", 0, 5, "initial vote"),))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            score((c1,), ("not-a-decision",))  # type: ignore[arg-type]

        with tempfile.TemporaryDirectory() as tmpdir:
            bad_root = Path(tmpdir) / "bad_root.json"
            bad_root.write_text("[]", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_cases(bad_root)

            bad_split = Path(tmpdir) / "bad_split.json"
            bad_split.write_text('{"validation": {}, "test": []}', encoding="utf-8")
            with self.assertRaises(ValueError):
                read_cases(bad_split)

            missing_field = Path(tmpdir) / "missing_field.json"
            missing_field.write_text(
                '{"validation": [{"id": "x", "rounds": ["AAAAA"]}], "test": []}',
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                read_cases(missing_field)


class ClinicalTriageRoutingTests(unittest.TestCase):
    def test_default_seeded_outcomes_and_isolation(self):
        result = run_clinical_triage_routing(seed=42)
        self.assertEqual(result["slug"], "clinical_triage_routing")
        self.assertEqual(result["selected_threshold"], 4)
        self.assertTrue(result["label_leakage_check"]["verified"])
        self.assertTrue(result["label_leakage_check"]["oracle_rejected_by_replay"])
        self.assertTrue(result["policies"]["oracle-only"]["diagnostic_only"])
        self.assertFalse(result["policies"]["selective"]["diagnostic_only"])

        sel = result["policies"]["selective"]
        vote = result["policies"]["vote"]
        fixed = result["policies"]["fixed"]
        no_ver = result["policies"]["selective_no_verifier"]
        ungated = result["policies"]["selective_ungated"]
        oracle = result["policies"]["oracle-only"]

        self.assertGreater(sel["accuracy"], vote["accuracy"])
        self.assertGreater(sel["accuracy"], fixed["accuracy"])
        self.assertGreater(sel["accuracy"], no_ver["accuracy"])
        self.assertGreater(sel["accuracy"], ungated["accuracy"])
        self.assertLess(sel["calls"], fixed["calls"])
        self.assertLess(sel["harmful_flips"], fixed["harmful_flips"])
        self.assertLess(sel["harmful_flips"], ungated["harmful_flips"])
        self.assertGreaterEqual(oracle["accuracy"], sel["accuracy"])
        self.assertGreater(result["operational_impact"]["calls_saved_vs_fixed"], 0)
        self.assertGreater(result["operational_impact"]["verifier_gated_count"], 0)
        self.assertEqual(sum(result["reason_counts"].values()), result["test_count"])
        self.assertGreater(result["reason_counts"]["consensus"], 0)
        self.assertGreater(result["reason_counts"]["no verifier"], 0)
        self.assertGreater(result["reason_counts"]["round limit"], 0)
        self.assertGreater(result["reason_counts"]["trace exhausted"], 0)

        # Symptom clusters align with ground-truth acuity pools
        val_enc, test_enc = build_clinical_triage_dataset(seed=42)
        for enc in val_enc + test_enc:
            self.assertIn(enc.symptom_cluster, ACUITY_CLUSTER_POOLS[enc.case.truth])

    def test_controlled_regimes_and_all_three_thresholds(self):
        # Validation forcing P=3 (strict majority): 3-2 is already right, saves calls
        val_p3 = [
            ClinicalEncounter(
                "v-p3-1",
                Case("v-p3-1", Trace(("AAABB", "AAAAB", "AAAAA"), True), "A"),
                0.4,
                True,
                "cardiopulmonary",
            ),
        ]
        # Validation forcing P=5 (unanimity): 4-1 wrong in round 0, corrects in round 1 to 5-0
        val_p5 = [
            ClinicalEncounter(
                "v-p5-1",
                Case("v-p5-1", Trace(("BBBBA", "AAAAA", "AAAAA"), True), "A"),
                0.5,
                True,
                "sepsis_screen",
            ),
        ]
        test_set = [
            ClinicalEncounter(
                "t-herd",
                Case("t-herd", Trace(("AAAAB", "BBBAA", "BBBBB"), True), "A"),
                0.7,
                True,
                "cardiopulmonary",
            ),
            ClinicalEncounter(
                "t-split",
                Case("t-split", Trace(("BBCCA", "AAAAB", "BBBBB"), True), "A"),
                0.6,
                True,
                "neurological",
            ),
            ClinicalEncounter(
                "t-nover",
                Case("t-nover", Trace(("AAABB", "BBBBA", "BBBBB"), False), "A"),
                0.8,
                False,
                "routine_intake",
            ),
            ClinicalEncounter(
                "t-trunc",
                Case("t-trunc", Trace(("AABCD",), True), "A"),
                0.5,
                True,
                "trauma",
            ),
            ClinicalEncounter(
                "t-limit",
                Case("t-limit", Trace(("BBCCA", "AABCC", "AAAAA"), True), "A"),
                0.4,
                True,
                "sepsis_screen",
            ),
        ]

        res_p3 = run_clinical_triage_routing(val_p3, test_set, limit=1)
        self.assertEqual(res_p3["selected_threshold"], 3)
        self.assertEqual(res_p3["reason_counts"]["no verifier"], 1)
        self.assertEqual(res_p3["reason_counts"]["trace exhausted"], 1)
        self.assertEqual(res_p3["reason_counts"]["round limit"], 1)
        self.assertEqual(res_p3["policies"]["selective_no_verifier"]["calls"], len(test_set) * PANEL)

        res_p5 = run_clinical_triage_routing(val_p5, test_set, limit=2)
        self.assertEqual(res_p5["selected_threshold"], 5)
        # Under P=5, t-herd is NOT shielded at round 0 (only 4/5 votes), so selective matches fixed on t-herd
        self.assertEqual(res_p5["policies"]["selective"]["harmful_flips"], 1)

    def test_counter_lexicographic_escalation_ranking(self):
        val = [
            ClinicalEncounter(
                "v-1",
                Case("v-1", Trace(("AAAAB", "BBBBA", "BBBBB"), True), "A"),
                0.5,
                True,
                "cardiopulmonary",
            ),
        ]
        # Inserted in ascending lexical order, strictly inverse of clinical escalation priority
        test = [
            ClinicalEncounter(
                "a-routine-low",
                Case("a-routine-low", Trace(("EEEEE", "EEEEE", "EEEEE"), True), "E"),
                0.10,
                True,
                "routine_intake",
            ),
            ClinicalEncounter(
                "m-urgent-mid",
                Case("m-urgent-mid", Trace(("CCCDD", "CCCCD", "CCCCC"), True), "C"),
                0.50,
                True,
                "trauma",
            ),
            ClinicalEncounter(
                "z-resus-critical",
                Case("z-resus-critical", Trace(("AABBC", "BBBBB", "BBBBB"), False), "A"),
                0.95,
                False,
                "cardiopulmonary",
            ),
        ]
        res = run_clinical_triage_routing(val, test, limit=2)
        ranked_ids = [row["encounter_id"] for row in res["escalation_ranking"]]
        ranked_scores = [row["escalation_score"] for row in res["escalation_ranking"]]
        self.assertEqual(ranked_ids, ["z-resus-critical", "m-urgent-mid", "a-routine-low"])
        self.assertGreater(ranked_scores[0], ranked_scores[1])
        self.assertGreater(ranked_scores[1], ranked_scores[2])

        # Tie-breaking test: identical observable profile inserted in reverse lexical order
        tie_test = [
            ClinicalEncounter(
                "b-tie",
                Case("b-tie", Trace(("CCCCC", "CCCCC"), True), "C"),
                0.40,
                True,
                "trauma",
            ),
            ClinicalEncounter(
                "a-tie",
                Case("a-tie", Trace(("CCCCC", "CCCCC"), True), "C"),
                0.40,
                True,
                "trauma",
            ),
        ]
        tie_res = run_clinical_triage_routing(val, tie_test, limit=1)
        self.assertEqual(
            [row["encounter_id"] for row in tie_res["escalation_ranking"]],
            ["a-tie", "b-tie"],
        )

    def test_debate_signal_driven_escalation_ranking_and_label_invariance(self):
        # Calibration forcing P=4: 3-2 wrong recovers to 4-1 truth, 4-1 truth flips in r1
        val = [
            ClinicalEncounter(
                "v-p4-a",
                Case("v-p4-a", Trace(("AAABB", "BBBBA", "BBBBB"), True), "B"),
                0.5,
                True,
                "trauma",
            ),
            ClinicalEncounter(
                "v-p4-b",
                Case("v-p4-b", Trace(("AAAAB", "BBBBA", "BBBBB"), True), "A"),
                0.5,
                True,
                "trauma",
            ),
        ]
        # Identical predicted_acuity='C' and patient_risk_factor=0.50 across all four encounters;
        # only selective-debate signals (initial disagreement, revisions, stopping reason) differ,
        # and IDs are counter-lexicographic to the expected risk order.
        test = [
            ClinicalEncounter(
                "a-unanimous",
                Case("a-unanimous", Trace(("CCCCC", "CCCCC", "CCCCC"), True), "C"),
                0.50,
                True,
                "trauma",
            ),
            ClinicalEncounter(
                "b-revised-consensus",
                Case("b-revised-consensus", Trace(("CCCDD", "CCCCD", "CCCCC"), True), "C"),
                0.50,
                True,
                "trauma",
            ),
            ClinicalEncounter(
                "m-round-limit",
                Case("m-round-limit", Trace(("CCDDE", "CCCDD", "CCCDD"), True), "C"),
                0.50,
                True,
                "trauma",
            ),
            ClinicalEncounter(
                "z-unverified-split",
                Case("z-unverified-split", Trace(("CCDDE", "DDDDD", "DDDDD"), False), "C"),
                0.50,
                False,
                "trauma",
            ),
        ]
        res = run_clinical_triage_routing(val, test, limit=2)
        self.assertEqual(res["selected_threshold"], 4)
        ranked_ids = [row["encounter_id"] for row in res["escalation_ranking"]]
        ranked_scores = [row["escalation_score"] for row in res["escalation_ranking"]]
        self.assertEqual(
            ranked_ids,
            ["z-unverified-split", "m-round-limit", "b-revised-consensus", "a-unanimous"],
        )
        for idx in range(len(ranked_scores) - 1):
            self.assertGreater(ranked_scores[idx], ranked_scores[idx + 1])

        # Observable escalation_ranking must be bit-for-bit invariant to test truth labels
        for alt_truth in ("E", "Z"):
            perturbed_test = [
                ClinicalEncounter(
                    enc.encounter_id,
                    Case(enc.case.key, enc.case.trace, alt_truth),
                    enc.patient_risk_factor,
                    enc.has_lab_panel,
                    enc.symptom_cluster,
                )
                for enc in test
            ]
            res_perturbed = run_clinical_triage_routing(val, perturbed_test, limit=2)
            self.assertEqual(res["escalation_ranking"], res_perturbed["escalation_ranking"])

    def test_clinical_revisions_and_unresolved_reason_isolation(self):
        # Hold verifier, predicted_acuity='C', patient_risk_factor=0.50, AND
        # initial_plurality_count==2 ('CCDDE') identical so only stopping reason
        # and revision count separate the encounters (counter-lexicographic IDs).
        val = [
            ClinicalEncounter(
                "v-iso-1",
                Case("v-iso-1", Trace(("AAABB", "BBBBA", "BBBBB"), True), "B"),
                0.5,
                True,
                "trauma",
            ),
            ClinicalEncounter(
                "v-iso-2",
                Case("v-iso-2", Trace(("AAAAB", "BBBBA", "BBBBB"), True), "A"),
                0.5,
                True,
                "trauma",
            ),
        ]
        test = [
            ClinicalEncounter(
                "a-consensus-r1",
                Case("a-consensus-r1", Trace(("CCDDE", "CCCCE", "CCCCE"), True), "C"),
                0.50,
                True,
                "trauma",
            ),
            ClinicalEncounter(
                "m-consensus-r2",
                Case("m-consensus-r2", Trace(("CCDDE", "CCDEE", "CCCCE"), True), "C"),
                0.50,
                True,
                "trauma",
            ),
            ClinicalEncounter(
                "x-round-limit",
                Case("x-round-limit", Trace(("CCDDE", "CCDEE", "CCDEE"), True), "C"),
                0.50,
                True,
                "trauma",
            ),
            ClinicalEncounter(
                "y-trace-exhausted",
                Case("y-trace-exhausted", Trace(("CCDDE",), True), "C"),
                0.50,
                True,
                "trauma",
            ),
            ClinicalEncounter(
                "z-no-verifier",
                Case("z-no-verifier", Trace(("CCDDE", "DDDDD", "DDDDD"), False), "C"),
                0.50,
                False,
                "trauma",
            ),
        ]
        res = run_clinical_triage_routing(val, test, limit=2)
        self.assertEqual(res["selected_threshold"], 4)
        ranked = res["escalation_ranking"]
        self.assertEqual(
            [row["encounter_id"] for row in ranked],
            [
                "z-no-verifier",
                "x-round-limit",
                "y-trace-exhausted",
                "m-consensus-r2",
                "a-consensus-r1",
            ],
        )
        by_id = {row["encounter_id"]: row for row in ranked}
        self.assertEqual((by_id["z-no-verifier"]["reason"], by_id["z-no-verifier"]["revisions"]), ("no verifier", 0))
        self.assertEqual((by_id["x-round-limit"]["reason"], by_id["x-round-limit"]["revisions"]), ("round limit", 2))
        self.assertEqual((by_id["y-trace-exhausted"]["reason"], by_id["y-trace-exhausted"]["revisions"]), ("trace exhausted", 0))
        self.assertEqual((by_id["m-consensus-r2"]["reason"], by_id["m-consensus-r2"]["revisions"]), ("consensus", 2))
        self.assertEqual((by_id["a-consensus-r1"]["reason"], by_id["a-consensus-r1"]["revisions"]), ("consensus", 1))
        self.assertAlmostEqual(by_id["z-no-verifier"]["escalation_score"], 7.875, places=6)
        self.assertAlmostEqual(by_id["x-round-limit"]["escalation_score"], 7.575, places=6)
        self.assertAlmostEqual(by_id["y-trace-exhausted"]["escalation_score"], 7.575, places=6)
        self.assertAlmostEqual(by_id["m-consensus-r2"]["escalation_score"], 6.975, places=6)
        self.assertAlmostEqual(by_id["a-consensus-r1"]["escalation_score"], 6.675, places=6)
        self.assertGreater(by_id["z-no-verifier"]["escalation_score"], by_id["x-round-limit"]["escalation_score"])
        self.assertGreater(by_id["y-trace-exhausted"]["escalation_score"], by_id["m-consensus-r2"]["escalation_score"])
        self.assertGreater(by_id["m-consensus-r2"]["escalation_score"], by_id["a-consensus-r1"]["escalation_score"])

    def test_compute_escalation_score_direct_validation(self):
        enc_unanimous = ClinicalEncounter(
            "direct-unanimous",
            Case("direct-unanimous", Trace(("CCCCC", "CCCCC"), True), "C"),
            0.50,
            True,
            "trauma",
        )
        enc_high_risk = ClinicalEncounter(
            "direct-high-risk",
            Case("direct-high-risk", Trace(("CCCCC", "CCCCC"), True), "C"),
            0.80,
            True,
            "trauma",
        )
        enc_split_3 = ClinicalEncounter(
            "direct-split-3",
            Case("direct-split-3", Trace(("CCCDD", "CCCCC"), True), "C"),
            0.50,
            True,
            "trauma",
        )
        enc_split_2 = ClinicalEncounter(
            "direct-split-2",
            Case("direct-split-2", Trace(("CCDDE", "CCCCC"), True), "C"),
            0.50,
            True,
            "trauma",
        )
        base = compute_escalation_score(enc_unanimous, "C", 0, "consensus")
        self.assertAlmostEqual(base, 4.5, places=6)
        # Isolate predicted_acuity
        self.assertAlmostEqual(compute_escalation_score(enc_unanimous, "A", 0, "consensus"), 7.5, places=6)
        self.assertAlmostEqual(compute_escalation_score(enc_unanimous, "E", 0, "consensus"), 1.5, places=6)
        # Isolate patient_risk_factor
        self.assertAlmostEqual(compute_escalation_score(enc_high_risk, "C", 0, "consensus"), 5.4, places=6)
        # Isolate initial_plurality_count disagreement
        self.assertAlmostEqual(compute_escalation_score(enc_split_3, "C", 0, "consensus"), 5.75, places=6)
        self.assertAlmostEqual(compute_escalation_score(enc_split_2, "C", 0, "consensus"), 6.375, places=6)
        # Isolate 'no verifier', 'round limit', 'trace exhausted', and revisions
        self.assertAlmostEqual(compute_escalation_score(enc_unanimous, "C", 0, "no verifier"), 6.0, places=6)
        self.assertAlmostEqual(compute_escalation_score(enc_unanimous, "C", 0, "round limit"), 5.7, places=6)
        self.assertAlmostEqual(compute_escalation_score(enc_unanimous, "C", 0, "trace exhausted"), 5.7, places=6)
        self.assertAlmostEqual(compute_escalation_score(enc_unanimous, "C", 1, "consensus"), 4.8, places=6)
        self.assertAlmostEqual(compute_escalation_score(enc_unanimous, "C", 2, "consensus"), 5.1, places=6)

        enc = enc_unanimous
        for bad_enc in (None, "not-an-encounter", enc.case):
            with self.assertRaises(ValueError):
                compute_escalation_score(bad_enc, "A", 0, "consensus")  # type: ignore[arg-type]
        for bad_acuity in ("", "a", "AB", "1", None, True):
            with self.assertRaises(ValueError):
                compute_escalation_score(enc, bad_acuity, 0, "consensus")  # type: ignore[arg-type]
        for bad_rev in (-1, True, False, 1.5, float("nan"), float("inf"), None):
            with self.assertRaises(ValueError):
                compute_escalation_score(enc, "A", bad_rev, "consensus")  # type: ignore[arg-type]
        for bad_reason in ("", "unknown reason", "all locked", None, 42):
            with self.assertRaises(ValueError):
                compute_escalation_score(enc, "A", 0, bad_reason)  # type: ignore[arg-type]

    def test_validation_and_defensive_copying(self):
        val, test = build_clinical_triage_dataset(seed=7, validation_size=6, test_size=8)
        val_list = list(val)
        test_list = list(test)
        snapshot_val = tuple(val_list)
        snapshot_test = tuple(test_list)

        res1 = run_clinical_triage_routing(val_list, test_list)
        self.assertEqual(tuple(val_list), snapshot_val)
        self.assertEqual(tuple(test_list), snapshot_test)

        # Mutate returned dict and confirm fresh call is unaffected
        res1["policies"]["selective"]["accuracy"] = -999.0
        res1["escalation_ranking"].clear()
        res2 = run_clinical_triage_routing(val_list, test_list)
        self.assertGreater(res2["policies"]["selective"]["accuracy"], 0.0)
        self.assertEqual(len(res2["escalation_ranking"]), len(test_list))

        # Invalid inputs
        with self.assertRaises(ValueError):
            run_clinical_triage_routing(val_list, None)
        with self.assertRaises(ValueError):
            run_clinical_triage_routing(None, test_list)
        for bad_seq in ({}, "abc", b"abc", bytearray(b"abc"), range(3), []):
            with self.assertRaises(ValueError):
                run_clinical_triage_routing(bad_seq, test_list)  # type: ignore[arg-type]
        for bad_num in (True, False, -1, 0.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                run_clinical_triage_routing(val_list, test_list, cost_per_call_usd=bad_num)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                run_clinical_triage_routing(val_list, test_list, latency_ms_per_round=bad_num)  # type: ignore[arg-type]
        for bad_int in (True, -1, 1.5, None):
            with self.assertRaises(ValueError):
                run_clinical_triage_routing(val_list, test_list, limit=bad_int)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            run_clinical_triage_routing(seed=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            run_clinical_triage_routing(val_list, val_list)  # overlapping IDs
        with self.assertRaises(ValueError):
            ClinicalEncounter(
                "bad-verifier",
                Case("bad-verifier", Trace(("AAAAA",), True), "A"),
                0.5,
                False,
                "trauma",
            )
        with self.assertRaises(ValueError):
            ClinicalEncounter(
                "bad-risk",
                Case("bad-risk", Trace(("AAAAA",), True), "A"),
                float("nan"),
                True,
                "trauma",
            )


class CiFlakyTriageTests(unittest.TestCase):
    def test_default_limit_sweep_and_all_stopping_reasons(self):
        result = run_ci_flaky_triage(seed=42)
        self.assertEqual(result["slug"], "ci_flaky_triage")
        self.assertEqual(result["limits"], [0, 1, 2, 3])
        self.assertEqual(len(result["limit_sweep"]), 4)
        self.assertTrue(result["label_leakage_check"]["verified"])

        by_lim = {row["limit"]: row for row in result["limit_sweep"]}
        # At limit=0, no revisions occur for any policy
        self.assertEqual(by_lim[0]["policies"]["fixed"]["calls"], result["test_count"] * PANEL)
        self.assertEqual(by_lim[0]["policies"]["selective"]["calls"], result["test_count"] * PANEL)

        # At default limit=2, all four selective stopping reasons + vote initial vote are active
        default_reasons = by_lim[2]["stopping_reasons"]
        self.assertEqual(default_reasons["vote"]["initial vote"], result["test_count"])
        self.assertGreater(default_reasons["selective"]["consensus"], 0)
        self.assertGreater(default_reasons["selective"]["no verifier"], 0)
        self.assertGreater(default_reasons["selective"]["round limit"], 0)
        self.assertGreater(default_reasons["selective"]["trace exhausted"], 0)
        self.assertEqual(
            default_reasons["selective_no_verifier"]["no verifier"], result["test_count"]
        )

        # Selective improves over limit=0 and beats vote, fixed, no_verifier, and ungated at default_limit=2
        sel2 = by_lim[2]["policies"]["selective"]
        vote2 = by_lim[2]["policies"]["vote"]
        fix2 = by_lim[2]["policies"]["fixed"]
        nv2 = by_lim[2]["policies"]["selective_no_verifier"]
        ung2 = by_lim[2]["policies"]["selective_ungated"]
        self.assertGreater(sel2["accuracy"], vote2["accuracy"])
        self.assertGreater(sel2["accuracy"], fix2["accuracy"])
        self.assertGreater(sel2["accuracy"], nv2["accuracy"])
        self.assertGreater(sel2["accuracy"], ung2["accuracy"])
        self.assertLess(sel2["calls"], fix2["calls"])
        self.assertLess(sel2["harmful_flips"], fix2["harmful_flips"])
        self.assertLess(sel2["harmful_flips"], ung2["harmful_flips"])

        # Limit 3 genuinely recovers late_r3_recovery cases missed at limit 2
        self.assertGreater(
            by_lim[3]["policies"]["selective"]["accuracy"],
            by_lim[2]["policies"]["selective"]["accuracy"],
        )
        self.assertGreater(
            by_lim[3]["policies"]["selective"]["calls"],
            by_lim[2]["policies"]["selective"]["calls"],
        )

    def test_counter_lexicographic_category_and_run_ranking(self):
        val = [
            CiFailureRun(
                "val-1",
                Case("val-1", Trace(("AAAAB", "BBBBA", "BBBBB"), True), "A"),
                "unit_suite",
                2.0,
                False,
            ),
        ]
        # Categories and run IDs inserted in ascending lexical order, inverse of domain risk
        test = [
            CiFailureRun(
                "a-run-clean",
                Case("a-run-clean", Trace(("AAAAA", "AAAAA", "AAAAA"), True), "A"),
                "a_low_risk",
                0.6,
                False,
            ),
            CiFailureRun(
                "m-run-timeout",
                Case("m-run-timeout", Trace(("AABCD",), True), "A"),
                "m_medium_risk",
                2.5,
                True,
            ),
            CiFailureRun(
                "z-run-critical",
                Case("z-run-critical", Trace(("AAAAB", "BBBBA", "BBBBB"), False), "A"),
                "z_high_risk",
                4.9,
                False,
            ),
        ]
        res = run_ci_flaky_triage(val, test, limits=(0, 1, 2), default_limit=2)
        cat_order = [row["category"] for row in res["category_risk_ranking"]]
        cat_scores = [row["harmful_flip_exposure"] for row in res["category_risk_ranking"]]
        self.assertEqual(cat_order, ["z_high_risk", "m_medium_risk", "a_low_risk"])
        self.assertGreater(cat_scores[0], cat_scores[1])
        self.assertGreater(cat_scores[1], cat_scores[2])

        run_order = [row["run_id"] for row in res["run_exposure_ranking"]]
        run_scores = [row["run_exposure"] for row in res["run_exposure_ranking"]]
        self.assertEqual(run_order, ["z-run-critical", "m-run-timeout", "a-run-clean"])
        self.assertGreater(run_scores[0], run_scores[1])
        self.assertGreater(run_scores[1], run_scores[2])

    def test_debate_signal_driven_ci_rankings_and_limit3_recovery(self):
        val = [
            CiFailureRun(
                "val-p4-1",
                Case("val-p4-1", Trace(("AAABB", "BBBBA", "BBBBB"), True), "B"),
                "unit_suite",
                2.0,
                False,
            ),
            CiFailureRun(
                "val-p4-2",
                Case("val-p4-2", Trace(("AAAAB", "BBBBA", "BBBBB"), True), "A"),
                "unit_suite",
                2.0,
                False,
            ),
        ]
        # Identical pipeline_criticality=3.0 across all runs/categories;
        # only selective-debate flip shielding and stopping reasons differ,
        # and names are counter-lexicographic to the expected risk order.
        test = [
            CiFailureRun(
                "a-run-clean",
                Case("a-run-clean", Trace(("AAAAA", "AAAAA", "AAAAA", "AAAAA"), True), "A"),
                "a_clean_cat",
                3.0,
                False,
            ),
            CiFailureRun(
                "m-run-timeout",
                Case("m-run-timeout", Trace(("AABCD",), True), "A"),
                "m_timeout_cat",
                3.0,
                True,
            ),
            CiFailureRun(
                "z-run-shielded",
                Case("z-run-shielded", Trace(("AAAAB", "BBBBA", "BBBBB", "BBBBB"), False), "A"),
                "z_shielded_cat",
                3.0,
                False,
            ),
            CiFailureRun(
                "l-run-late-r3",
                Case("l-run-late-r3", Trace(("BBCCA", "BBBAA", "BBBAA", "AAAAB"), True), "A"),
                "l_late_r3_cat",
                3.0,
                False,
            ),
        ]
        res = run_ci_flaky_triage(val, test, limits=(0, 1, 2, 3), default_limit=2)
        by_lim = {row["limit"]: row for row in res["limit_sweep"]}
        # At limit=2, l-run-late-r3 stops at round 2 with B (wrong); at limit=3, recovers A (truth)
        self.assertGreater(
            by_lim[3]["policies"]["selective"]["accuracy"],
            by_lim[2]["policies"]["selective"]["accuracy"],
        )

        cat_order = [row["category"] for row in res["category_risk_ranking"]]
        cat_scores = [row["harmful_flip_exposure"] for row in res["category_risk_ranking"]]
        self.assertEqual(cat_order[0], "z_shielded_cat")
        self.assertEqual(cat_order[1], "m_timeout_cat")
        self.assertGreater(cat_scores[0], cat_scores[1])
        self.assertGreater(cat_scores[1], cat_scores[-1])

        run_order = [row["run_id"] for row in res["run_exposure_ranking"]]
        run_scores = [row["run_exposure"] for row in res["run_exposure_ranking"]]
        self.assertEqual(
            run_order,
            ["z-run-shielded", "m-run-timeout", "l-run-late-r3", "a-run-clean"],
        )
        for idx in range(len(run_scores) - 1):
            self.assertGreater(run_scores[idx], run_scores[idx + 1])

    def test_ci_harmful_flip_and_stopping_signal_isolation(self):
        # Hold pipeline_criticality=2.0 identical across all runs/categories so every
        # individual category and run ranking term is cleanly isolated with counter-lexicographic IDs.
        val = [
            CiFailureRun(
                "val-iso-1",
                Case("val-iso-1", Trace(("AAABB", "BBBBA", "BBBBB"), True), "B"),
                "unit_suite",
                2.0,
                False,
            ),
            CiFailureRun(
                "val-iso-2",
                Case("val-iso-2", Trace(("AAAAB", "BBBBA", "BBBBB"), True), "A"),
                "unit_suite",
                2.0,
                False,
            ),
        ]
        test = [
            # Clean verified consensus: no flip, no timeout, no unverified
            CiFailureRun(
                "a-clean",
                Case("a-clean", Trace(("AAAAA", "AAAAA", "AAAAA"), True), "A"),
                "a_clean",
                2.0,
                False,
            ),
            # Verified round-limit stop without flip: isolates run 'round limit' (+0.8)
            CiFailureRun(
                "m-round-limit",
                Case("m-round-limit", Trace(("AABBC", "AABBC", "AABBC"), True), "A"),
                "m_round_limit",
                2.0,
                False,
            ),
            # Verified timeout without flip: isolates timeout_rate (+1.5) & run 'trace exhausted' (+1.2)
            CiFailureRun(
                "v-timeout-clean",
                Case("v-timeout-clean", Trace(("AABCD",), True), "A"),
                "v_timeout_clean",
                2.0,
                True,
            ),
            # Unverified without flip: isolates unverified_rate (+2.0) & run 'no verifier' (+1.5)
            CiFailureRun(
                "w-unverified-clean",
                Case("w-unverified-clean", Trace(("AAAAA", "AAAAA", "AAAAA"), False), "A"),
                "w_unverified_clean",
                2.0,
                False,
            ),
            # Verified consensus where BOTH fixed and selective flip: isolates fixed_flip_rate (flips_shielded=0)
            CiFailureRun(
                "y-unshielded-flip",
                Case("y-unshielded-flip", Trace(("AABCD", "BBBBA", "BBBBB"), True), "A"),
                "y_unshielded_flip",
                2.0,
                False,
            ),
            # Verified consensus where fixed flips and selective shields: isolates flips_shielded (+0.5) & fixed_harmful_flip (+3.0)
            CiFailureRun(
                "z-herd-shielded",
                Case("z-herd-shielded", Trace(("AAAAB", "BBBBA", "BBBBB"), True), "A"),
                "z_herd_shielded",
                2.0,
                False,
            ),
        ]
        res = run_ci_flaky_triage(val, test, limits=(0, 1, 2), default_limit=2)
        self.assertEqual(res["default_summary"]["selected_threshold"], 4)

        cat_by_name = {row["category"]: row for row in res["category_risk_ranking"]}
        self.assertEqual(
            [row["category"] for row in res["category_risk_ranking"]],
            [
                "z_herd_shielded",
                "y_unshielded_flip",
                "w_unverified_clean",
                "v_timeout_clean",
                "a_clean",
                "m_round_limit",
            ],
        )
        self.assertAlmostEqual(cat_by_name["z_herd_shielded"]["harmful_flip_exposure"], 10.5, places=6)
        self.assertAlmostEqual(cat_by_name["y_unshielded_flip"]["harmful_flip_exposure"], 10.0, places=6)
        self.assertAlmostEqual(cat_by_name["w_unverified_clean"]["harmful_flip_exposure"], 4.0, places=6)
        self.assertAlmostEqual(cat_by_name["v_timeout_clean"]["harmful_flip_exposure"], 3.5, places=6)
        self.assertAlmostEqual(cat_by_name["a_clean"]["harmful_flip_exposure"], 2.0, places=6)

        run_by_id = {row["run_id"]: row for row in res["run_exposure_ranking"]}
        self.assertEqual(
            [row["run_id"] for row in res["run_exposure_ranking"]],
            [
                "y-unshielded-flip",
                "z-herd-shielded",
                "w-unverified-clean",
                "v-timeout-clean",
                "m-round-limit",
                "a-clean",
            ],
        )
        self.assertAlmostEqual(run_by_id["z-herd-shielded"]["run_exposure"], 5.0, places=6)
        self.assertAlmostEqual(run_by_id["y-unshielded-flip"]["run_exposure"], 5.0, places=6)
        self.assertAlmostEqual(run_by_id["w-unverified-clean"]["run_exposure"], 3.5, places=6)
        self.assertAlmostEqual(run_by_id["v-timeout-clean"]["run_exposure"], 3.2, places=6)
        self.assertAlmostEqual(run_by_id["m-round-limit"]["run_exposure"], 2.8, places=6)
        self.assertAlmostEqual(run_by_id["a-clean"]["run_exposure"], 2.0, places=6)

    def test_ci_compute_helpers_direct_validation(self):
        # Isolate every single term of compute_category_flip_exposure
        cat_base = compute_category_flip_exposure(
            mean_criticality=2.0,
            fixed_flip_rate=0.0,
            unverified_rate=0.0,
            timeout_rate=0.0,
            flips_shielded=0,
        )
        self.assertAlmostEqual(cat_base, 2.0, places=6)
        self.assertAlmostEqual(
            compute_category_flip_exposure(
                mean_criticality=3.0,
                fixed_flip_rate=0.0,
                unverified_rate=0.0,
                timeout_rate=0.0,
                flips_shielded=0,
            ),
            3.0,
            places=6,
        )
        self.assertAlmostEqual(
            compute_category_flip_exposure(
                mean_criticality=2.0,
                fixed_flip_rate=0.5,
                unverified_rate=0.0,
                timeout_rate=0.0,
                flips_shielded=0,
            ),
            6.0,
            places=6,
        )
        self.assertAlmostEqual(
            compute_category_flip_exposure(
                mean_criticality=2.0,
                fixed_flip_rate=0.0,
                unverified_rate=0.5,
                timeout_rate=0.0,
                flips_shielded=0,
            ),
            3.0,
            places=6,
        )
        self.assertAlmostEqual(
            compute_category_flip_exposure(
                mean_criticality=2.0,
                fixed_flip_rate=0.0,
                unverified_rate=0.0,
                timeout_rate=0.5,
                flips_shielded=0,
            ),
            2.75,
            places=6,
        )
        self.assertAlmostEqual(
            compute_category_flip_exposure(
                mean_criticality=2.0,
                fixed_flip_rate=0.0,
                unverified_rate=0.0,
                timeout_rate=0.0,
                flips_shielded=2,
            ),
            3.0,
            places=6,
        )
        # Negative signed flips_shielded (selective worse than fixed) is allowed and clamped at 0
        self.assertAlmostEqual(
            compute_category_flip_exposure(
                mean_criticality=2.0,
                fixed_flip_rate=0.0,
                unverified_rate=0.0,
                timeout_rate=0.0,
                flips_shielded=-2,
            ),
            2.0,
            places=6,
        )
        # Tiny positive criticality (1e-7) must be accepted cleanly without raising ValueError
        tiny_cat_score = compute_category_flip_exposure(
            mean_criticality=1e-7,
            fixed_flip_rate=0.5,
            unverified_rate=0.0,
            timeout_rate=0.0,
            flips_shielded=0,
        )
        self.assertTrue(math.isfinite(tiny_cat_score))
        self.assertGreaterEqual(tiny_cat_score, 0.0)

        run_crit2 = CiFailureRun(
            "r-direct-2",
            Case("r-direct-2", Trace(("AAAAA",), True), "A"),
            "unit_suite",
            2.0,
            False,
        )
        run_crit4 = CiFailureRun(
            "r-direct-4",
            Case("r-direct-4", Trace(("AAAAA",), True), "A"),
            "unit_suite",
            4.0,
            False,
        )
        # Isolate every single term of compute_run_exposure
        self.assertAlmostEqual(compute_run_exposure(run_crit2, False, "consensus"), 2.0, places=6)
        self.assertAlmostEqual(compute_run_exposure(run_crit4, False, "consensus"), 4.0, places=6)
        self.assertAlmostEqual(compute_run_exposure(run_crit2, True, "consensus"), 5.0, places=6)
        self.assertAlmostEqual(compute_run_exposure(run_crit2, False, "no verifier"), 3.5, places=6)
        self.assertAlmostEqual(compute_run_exposure(run_crit2, False, "trace exhausted"), 3.2, places=6)
        self.assertAlmostEqual(compute_run_exposure(run_crit2, False, "round limit"), 2.8, places=6)

        run = run_crit2
        for bad_crit in (0.0, -1.0, 10.1, float("nan"), float("inf"), True, False, None):
            with self.assertRaises(ValueError):
                compute_category_flip_exposure(
                    mean_criticality=bad_crit,  # type: ignore[arg-type]
                    fixed_flip_rate=0.1,
                    unverified_rate=0.1,
                    timeout_rate=0.1,
                    flips_shielded=0,
                )
        for bad_rate in (-0.01, 1.01, float("nan"), float("inf"), True, None):
            with self.assertRaises(ValueError):
                compute_category_flip_exposure(
                    mean_criticality=2.0,
                    fixed_flip_rate=bad_rate,  # type: ignore[arg-type]
                    unverified_rate=0.1,
                    timeout_rate=0.1,
                    flips_shielded=0,
                )
            with self.assertRaises(ValueError):
                compute_category_flip_exposure(
                    mean_criticality=2.0,
                    fixed_flip_rate=0.1,
                    unverified_rate=bad_rate,  # type: ignore[arg-type]
                    timeout_rate=0.1,
                    flips_shielded=0,
                )
            with self.assertRaises(ValueError):
                compute_category_flip_exposure(
                    mean_criticality=2.0,
                    fixed_flip_rate=0.1,
                    unverified_rate=0.1,
                    timeout_rate=bad_rate,  # type: ignore[arg-type]
                    flips_shielded=0,
                )
        for bad_flips in (True, False, 1.5, float("nan"), None, "1"):
            with self.assertRaises(ValueError):
                compute_category_flip_exposure(
                    mean_criticality=2.0,
                    fixed_flip_rate=0.1,
                    unverified_rate=0.1,
                    timeout_rate=0.1,
                    flips_shielded=bad_flips,  # type: ignore[arg-type]
                )

        self.assertGreater(compute_run_exposure(run, True, "consensus"), 0.0)
        for bad_run in (None, "not-a-run", run.case):
            with self.assertRaises(ValueError):
                compute_run_exposure(bad_run, True, "consensus")  # type: ignore[arg-type]
        for bad_bool in ("false", 1, 0, None):
            with self.assertRaises(ValueError):
                compute_run_exposure(run, bad_bool, "consensus")  # type: ignore[arg-type]
        for bad_reason in ("", "invalid", None, 7):
            with self.assertRaises(ValueError):
                compute_run_exposure(run, False, bad_reason)  # type: ignore[arg-type]

    def test_validation_and_defensive_copying(self):
        val, test = build_ci_flaky_dataset(seed=3, validation_size=6, test_size=8)
        val_list = list(val)
        test_list = list(test)
        res = run_ci_flaky_triage(val_list, test_list, limits=(0, 2), default_limit=2)
        # Verify default_summary is NOT aliased to limit_sweep entry
        default_sweep_entry = next(row for row in res["limit_sweep"] if row["limit"] == 2)
        self.assertIsNot(res["default_summary"], default_sweep_entry)
        orig_sweep_acc = default_sweep_entry["policies"]["selective"]["accuracy"]
        res["default_summary"]["policies"]["selective"]["accuracy"] = -999.0
        self.assertEqual(
            default_sweep_entry["policies"]["selective"]["accuracy"],
            orig_sweep_acc,
        )
        res["category_risk_ranking"].clear()
        res_fresh = run_ci_flaky_triage(val_list, test_list, limits=(0, 2), default_limit=2)
        self.assertGreater(len(res_fresh["category_risk_ranking"]), 0)

        # Tiny valid positive pipeline_criticality <= 5e-7 must not crash from premature rounding
        for tiny_crit in (1e-7, 4e-7, 5e-7, 1e-6):
            tv = [
                CiFailureRun(
                    "val-tiny",
                    Case("val-tiny", Trace(("AAAAA",), True), "A"),
                    "unit_suite",
                    tiny_crit,
                    False,
                )
            ]
            tt = [
                CiFailureRun(
                    "test-tiny",
                    Case("test-tiny", Trace(("AAAAA",), True), "A"),
                    "unit_suite",
                    tiny_crit,
                    False,
                )
            ]
            tiny_res = run_ci_flaky_triage(tv, tt, limits=(0, 1), default_limit=1)
            self.assertEqual(tiny_res["test_count"], 1)
            self.assertTrue(
                math.isfinite(tiny_res["category_risk_ranking"][0]["harmful_flip_exposure"])
            )

        with self.assertRaises(ValueError):
            run_ci_flaky_triage(val_list, test_list, limits=(), default_limit=0)
        with self.assertRaises(ValueError):
            run_ci_flaky_triage(val_list, test_list, limits=(1, 1), default_limit=1)
        with self.assertRaises(ValueError):
            run_ci_flaky_triage(val_list, test_list, limits=(0, 1), default_limit=2)
        with self.assertRaises(ValueError):
            run_ci_flaky_triage(val_list, test_list, limits=(True,), default_limit=1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            run_ci_flaky_triage(val_list, test_list, limits=(-1, 0), default_limit=0)
        for bad_seq in ({}, "abc", b"abc", range(2)):
            with self.assertRaises(ValueError):
                run_ci_flaky_triage(bad_seq, test_list)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            CiFailureRun(
                "bad-crit",
                Case("bad-crit", Trace(("AAAAA",), True), "A"),
                "unit_suite",
                float("inf"),
                False,
            )


class ComplianceQueueAuditTests(unittest.TestCase):
    def test_default_multi_queue_calibration_budget_and_sla(self):
        result = run_compliance_queue_audit(seed=42)
        self.assertEqual(result["slug"], "compliance_queue_audit")
        self.assertEqual(result["queue_count"], 4)
        self.assertTrue(result["portfolio_impact"]["all_queues_non_leakage_verified"])

        by_queue = {row["queue_id"]: row for row in result["queue_governance_ranking"]}
        # Heterogeneous calibration: kyc_onboarding picks P=3 while high-error queues pick P=4
        self.assertEqual(by_queue["kyc_onboarding"]["selected_threshold"], 3)
        self.assertEqual(by_queue["payments_fraud"]["selected_threshold"], 4)
        self.assertEqual(by_queue["aml_screening"]["selected_threshold"], 4)
        self.assertEqual(by_queue["content_policy"]["selected_threshold"], 4)

        # Every queue compares all three stopping rules against budget & SLA
        for row in result["queue_governance_ranking"]:
            self.assertEqual(
                set(row["threshold_comparison"].keys()),
                {"majority", "supermajority", "unanimity"},
            )
            self.assertTrue(row["policies"]["selective"]["within_budget"])
            self.assertFalse(row["policies"]["fixed"]["within_budget"])
            self.assertTrue(row["policies"]["oracle-only"]["diagnostic_only"])

        port = result["portfolio_policies"]
        self.assertGreater(port["selective"]["accuracy"], port["vote"]["accuracy"])
        self.assertGreater(port["selective"]["accuracy"], port["fixed"]["accuracy"])
        self.assertGreater(
            port["selective"]["accuracy"], port["selective_no_verifier"]["accuracy"]
        )
        self.assertGreater(
            port["selective"]["accuracy"], port["selective_ungated"]["accuracy"]
        )
        self.assertLess(port["selective"]["calls"], port["fixed"]["calls"])
        self.assertLess(port["selective"]["harmful_flips"], port["fixed"]["harmful_flips"])
        self.assertLess(
            port["selective"]["harmful_flips"], port["selective_ungated"]["harmful_flips"]
        )
        self.assertEqual(result["portfolio_impact"]["queues_selective_within_budget"], 4)
        self.assertEqual(result["portfolio_impact"]["queues_fixed_within_budget"], 0)
        # Normalized flip-avoidance rate keeps high-materiality aml_screening at top
        self.assertEqual(result["queue_governance_ranking"][0]["queue_id"], "aml_screening")

    def test_counter_lexicographic_queue_governance_ranking(self):
        # Three queues inserted in ascending lexical ID order, inverse of governance priority
        q_low = ComplianceQueueSpec(
            queue_id="a_low_priority",
            validation=(Case("a-v1", Trace(("AAAAA", "AAAAA", "AAAAA"), True), "A"),),
            test=(Case("a-t1", Trace(("AAAAA", "AAAAA", "AAAAA"), True), "A"),),
            max_calls=15,
            min_accuracy=0.80,
            materiality_weight=1.0,
        )
        q_mid = ComplianceQueueSpec(
            queue_id="m_mid_priority",
            validation=(Case("m-v1", Trace(("AAAAB", "BBBBA", "BBBBB"), True), "A"),),
            test=(
                Case("m-t1", Trace(("AAAAB", "BBBBA", "BBBBB"), True), "A"),
                Case("m-t2", Trace(("BBCCA", "AAAAB", "AAAAA"), True), "A"),
            ),
            max_calls=20,
            min_accuracy=0.80,
            materiality_weight=3.0,
        )
        q_top = ComplianceQueueSpec(
            queue_id="z_top_priority",
            validation=(Case("z-v1", Trace(("AAAAB", "BBBBA", "BBBBB"), True), "A"),),
            test=(
                Case("z-t1", Trace(("AAAAB", "BBBBA", "BBBBB"), True), "A"),
                Case("z-t2", Trace(("AAAAB", "BBBBA", "BBBBB"), True), "A"),
                Case("z-t3", Trace(("BBCCA", "AAAAB", "BBBBB"), True), "A"),
            ),
            max_calls=25,
            min_accuracy=0.85,
            materiality_weight=8.0,
        )
        res = run_compliance_queue_audit([q_low, q_mid, q_top])
        order = [row["queue_id"] for row in res["queue_governance_ranking"]]
        scores = [row["governance_priority"] for row in res["queue_governance_ranking"]]
        self.assertEqual(order, ["z_top_priority", "m_mid_priority", "a_low_priority"])
        self.assertGreater(scores[0], scores[1])
        self.assertGreater(scores[1], scores[2])

    def test_debate_signal_driven_governance_ranking_and_volume_invariance(self):
        # Part 1: Equal materiality_weight=3.0 across all three queues;
        # only selective-debate accuracy gains, flip-avoidance rate, and budget overruns differ,
        # and queue IDs are counter-lexicographic to expected governance priority.
        q_base = ComplianceQueueSpec(
            queue_id="a_baseline_equal_mat",
            validation=(Case("ab-v1", Trace(("AAAAA", "AAAAA", "AAAAA"), True), "A"),),
            test=(
                Case("ab-t1", Trace(("AAAAA", "AAAAA", "AAAAA"), True), "A"),
                Case("ab-t2", Trace(("AAAAA", "AAAAA", "AAAAA"), True), "A"),
            ),
            max_calls=20,
            min_accuracy=0.80,
            materiality_weight=3.0,
        )
        q_shielded = ComplianceQueueSpec(
            queue_id="m_shielded_equal_mat",
            validation=(Case("ms-v1", Trace(("AAAAB", "BBBBA", "BBBBB"), True), "A"),),
            test=(
                Case("ms-t1", Trace(("AAAAB", "BBBBA", "BBBBB"), True), "A"),
                Case("ms-t2", Trace(("AAAAB", "BBBBA", "BBBBB"), True), "A"),
            ),
            max_calls=20,
            min_accuracy=0.80,
            materiality_weight=3.0,
        )
        q_breach = ComplianceQueueSpec(
            queue_id="z_budget_overrun_equal_mat",
            validation=(Case("zb-v1", Trace(("AAAAB", "BBBBA", "BBBBB"), True), "A"),),
            test=(
                Case("zb-t1", Trace(("AAAAB", "BBBBA", "BBBBB"), True), "A"),
                Case("zb-t2", Trace(("AAAAB", "BBBBA", "BBBBB"), True), "A"),
            ),
            max_calls=5,
            min_accuracy=0.80,
            materiality_weight=3.0,
        )
        res = run_compliance_queue_audit([q_base, q_shielded, q_breach])
        order = [row["queue_id"] for row in res["queue_governance_ranking"]]
        scores = [row["governance_priority"] for row in res["queue_governance_ranking"]]
        self.assertEqual(
            order,
            ["z_budget_overrun_equal_mat", "m_shielded_equal_mat", "a_baseline_equal_mat"],
        )
        self.assertGreater(scores[0], scores[1])
        self.assertGreater(scores[1], scores[2])

        # Part 2: Normalized flip-avoidance rate prevents large compliant low-materiality queue
        # volume from drowning out a smaller high-materiality queue with SLA/budget pressure.
        large_low_mat = ComplianceQueueSpec(
            queue_id="a_large_compliant",
            validation=(Case("lc-v1", Trace(("AAAAB", "BBBBA", "BBBBB"), True), "A"),),
            test=tuple(
                Case(f"lc-t{i}", Trace(("AAAAB", "BBBBA", "BBBBB"), True), "A")
                for i in range(40)
            ),
            max_calls=400,
            min_accuracy=0.80,
            materiality_weight=1.0,
        )
        small_high_mat = ComplianceQueueSpec(
            queue_id="z_small_high_materiality",
            validation=(Case("sh-v1", Trace(("AAAAB", "BBBBA", "BBBBB"), True), "A"),),
            test=(
                Case("sh-t1", Trace(("AAAAB", "BBBBA", "BBBBB"), True), "A"),
                Case("sh-t2", Trace(("BBBBA", "AAABB", "AAAAA"), True), "A"),
            ),
            max_calls=5,
            min_accuracy=0.95,
            materiality_weight=5.0,
        )
        vol_res = run_compliance_queue_audit([large_low_mat, small_high_mat])
        self.assertEqual(
            [row["queue_id"] for row in vol_res["queue_governance_ranking"]],
            ["z_small_high_materiality", "a_large_compliant"],
        )

    def test_compliance_isolated_governance_terms(self):
        # 1. Isolate 4.0 * sla_gap (identical materiality, budget compliance, accuracy=0.5, 0 savings/flips)
        q_sla_ok = ComplianceQueueSpec(
            queue_id="a_sla_ok",
            validation=(Case("sla-ok-v1", Trace(("AAAAA",), True), "A"),),
            test=(
                Case("sla-ok-t1", Trace(("AAAAA",), True), "A"),
                Case("sla-ok-t2", Trace(("BBBBB",), True), "A"),
            ),
            max_calls=100,
            min_accuracy=0.40,
            materiality_weight=3.0,
            limit=0,
        )
        q_sla_breach = ComplianceQueueSpec(
            queue_id="z_sla_breach",
            validation=(Case("sla-br-v1", Trace(("AAAAA",), True), "A"),),
            test=(
                Case("sla-br-t1", Trace(("AAAAA",), True), "A"),
                Case("sla-br-t2", Trace(("BBBBB",), True), "A"),
            ),
            max_calls=100,
            min_accuracy=0.95,
            materiality_weight=3.0,
            limit=0,
        )
        sla_res = run_compliance_queue_audit([q_sla_ok, q_sla_breach])
        self.assertEqual(
            [row["queue_id"] for row in sla_res["queue_governance_ranking"]],
            ["z_sla_breach", "a_sla_ok"],
        )
        self.assertAlmostEqual(sla_res["queue_governance_ranking"][0]["governance_priority"], 4.8, places=6)
        self.assertAlmostEqual(sla_res["queue_governance_ranking"][1]["governance_priority"], 3.0, places=6)

        # 2. Isolate 2.0 * call_savings_ratio (identical materiality, accuracy=1.0, 0 flips, within budget & SLA)
        q_zero_sav = ComplianceQueueSpec(
            queue_id="a_zero_call_savings",
            validation=(Case("zs-v1", Trace(("AAAAA", "AAAAA", "AAAAA"), True), "A"),),
            test=(Case("zs-t1", Trace(("AAAAA", "AAAAA", "AAAAA"), True), "A"),),
            max_calls=100,
            min_accuracy=0.80,
            materiality_weight=3.0,
            limit=0,
        )
        q_high_sav = ComplianceQueueSpec(
            queue_id="z_high_call_savings",
            validation=(Case("hs-v1", Trace(("AAAAA", "AAAAA", "AAAAA"), True), "A"),),
            test=(Case("hs-t1", Trace(("AAAAA", "AAAAA", "AAAAA"), True), "A"),),
            max_calls=100,
            min_accuracy=0.80,
            materiality_weight=3.0,
            limit=2,
        )
        sav_res = run_compliance_queue_audit([q_zero_sav, q_high_sav])
        self.assertEqual(
            [row["queue_id"] for row in sav_res["queue_governance_ranking"]],
            ["z_high_call_savings", "a_zero_call_savings"],
        )
        self.assertAlmostEqual(sav_res["queue_governance_ranking"][0]["governance_priority"], 7.0, places=6)
        self.assertAlmostEqual(sav_res["queue_governance_ranking"][1]["governance_priority"], 3.0, places=6)

        # 3. Isolate 3.0 * budget_overrun_ratio (identical traces/materiality/SLA, differing only in max_calls)
        q_under_b = ComplianceQueueSpec(
            queue_id="a_under_budget",
            validation=(Case("ub-v1", Trace(("AAAAA",), True), "A"),),
            test=(Case("ub-t1", Trace(("AAAAA",), True), "A"),),
            max_calls=10,
            min_accuracy=0.80,
            materiality_weight=3.0,
            limit=0,
        )
        q_over_b = ComplianceQueueSpec(
            queue_id="z_over_budget",
            validation=(Case("ob-v1", Trace(("AAAAA",), True), "A"),),
            test=(Case("ob-t1", Trace(("AAAAA",), True), "A"),),
            max_calls=2,
            min_accuracy=0.80,
            materiality_weight=3.0,
            limit=0,
        )
        bud_res = run_compliance_queue_audit([q_under_b, q_over_b])
        self.assertEqual(
            [row["queue_id"] for row in bud_res["queue_governance_ranking"]],
            ["z_over_budget", "a_under_budget"],
        )
        self.assertAlmostEqual(bud_res["queue_governance_ranking"][0]["governance_priority"], 7.5, places=6)
        self.assertAlmostEqual(bud_res["queue_governance_ranking"][1]["governance_priority"], 3.0, places=6)

        # 4. Isolate 3.0 * net_accuracy_gain (0 call savings, 0 flips, within budget & SLA)
        q_no_gain = ComplianceQueueSpec(
            queue_id="a_no_acc_gain",
            validation=(
                Case("ng-v1", Trace(("AAABB", "BBBBA", "BBBBB"), True), "B"),
                Case("ng-v2", Trace(("AAAAB", "BBBBA", "BBBBB"), True), "A"),
            ),
            test=(Case("ng-t1", Trace(("ABABC", "AAAAA"), True), "A"),),
            max_calls=50,
            min_accuracy=0.80,
            materiality_weight=3.0,
            limit=1,
        )
        q_pure_gain = ComplianceQueueSpec(
            queue_id="z_pure_acc_gain",
            validation=(
                Case("pg-v1", Trace(("AAABB", "BBBBA", "BBBBB"), True), "B"),
                Case("pg-v2", Trace(("AAAAB", "BBBBA", "BBBBB"), True), "A"),
            ),
            test=(Case("pg-t1", Trace(("BBCCA", "AAAAA"), True), "A"),),
            max_calls=50,
            min_accuracy=0.80,
            materiality_weight=3.0,
            limit=1,
        )
        gain_res = run_compliance_queue_audit([q_no_gain, q_pure_gain])
        self.assertEqual(
            [row["queue_id"] for row in gain_res["queue_governance_ranking"]],
            ["z_pure_acc_gain", "a_no_acc_gain"],
        )
        self.assertAlmostEqual(gain_res["queue_governance_ranking"][0]["governance_priority"], 12.0, places=6)
        self.assertAlmostEqual(gain_res["queue_governance_ranking"][1]["governance_priority"], 3.0, places=6)

        # 5. Isolate 2.5 * flip_avoidance_rate (identical materiality=3, net_acc_gain=1, call_savings=1/3, within budget & SLA)
        q_no_flip = ComplianceQueueSpec(
            queue_id="a_no_flip_avoid",
            validation=(
                Case("nf-v1", Trace(("AAABB", "BBBBA", "BBBBB"), True), "B"),
                Case("nf-v2", Trace(("AAAAB", "BBBBA", "BBBBB"), True), "A"),
            ),
            test=(Case("nf-t1", Trace(("BBCCA", "AAAAB", "BBBBB"), True), "A"),),
            max_calls=50,
            min_accuracy=0.80,
            materiality_weight=3.0,
            limit=2,
        )
        q_flip_shield = ComplianceQueueSpec(
            queue_id="z_flip_shield",
            validation=(
                Case("fs-v1", Trace(("AAABB", "BBBBA", "BBBBB"), True), "B"),
                Case("fs-v2", Trace(("AAAAB", "BBBBA", "BBBBB"), True), "A"),
            ),
            test=(Case("fs-t1", Trace(("AABCD", "AAAAB", "BBBBB"), True), "A"),),
            max_calls=50,
            min_accuracy=0.80,
            materiality_weight=3.0,
            limit=2,
        )
        flip_res = run_compliance_queue_audit([q_no_flip, q_flip_shield])
        self.assertEqual(
            [row["queue_id"] for row in flip_res["queue_governance_ranking"]],
            ["z_flip_shield", "a_no_flip_avoid"],
        )
        self.assertAlmostEqual(flip_res["queue_governance_ranking"][0]["governance_priority"], 21.5, places=6)
        self.assertAlmostEqual(flip_res["queue_governance_ranking"][1]["governance_priority"], 14.0, places=6)

    def test_compliance_queue_spec_immutability_and_direct_priority_validation(self):
        val_list = [Case("im-v1", Trace(("AAAAB", "BBBBA", "BBBBB"), True), "A")]
        test_list = [Case("im-t1", Trace(("AAAAB", "BBBBA", "BBBBB"), True), "A")]
        spec = ComplianceQueueSpec(
            queue_id="q_immut",
            validation=val_list,  # type: ignore[arg-type]
            test=test_list,  # type: ignore[arg-type]
            max_calls=20,
            min_accuracy=0.80,
            materiality_weight=2.0,
        )
        self.assertIsInstance(spec.validation, tuple)
        self.assertIsInstance(spec.test, tuple)
        self.assertIsInstance(hash(spec), int)

        r1 = run_compliance_queue_audit([spec])
        # Mutate caller's lists aggressively after construction
        val_list.append(Case("im-t1", Trace(("BBBBB", "BBBBB", "BBBBB"), True), "A"))
        test_list[0] = Case("im-t1", Trace(("BBBBB", "BBBBB", "BBBBB"), True), "A")
        test_list.clear()
        r2 = run_compliance_queue_audit([spec])
        self.assertEqual(len(spec.validation), 1)
        self.assertEqual(len(spec.test), 1)
        self.assertEqual(r1, r2)
        self.assertEqual(r2["portfolio_policies"]["selective"]["accuracy"], 1.0)

        sc = Score(2, 2, 0, 0, 10)
        # Isolate every single term of compute_governance_priority
        base_gp = compute_governance_priority(
            materiality_weight=2.0,
            selective_score=sc,
            fixed_score=sc,
            vote_score=sc,
            max_calls=20,
            min_accuracy=0.8,
        )
        self.assertAlmostEqual(base_gp, 2.0, places=6)
        # materiality_weight
        self.assertAlmostEqual(
            compute_governance_priority(
                materiality_weight=4.0,
                selective_score=sc,
                fixed_score=sc,
                vote_score=sc,
                max_calls=20,
                min_accuracy=0.8,
            ),
            4.0,
            places=6,
        )
        # net_accuracy_gain
        self.assertAlmostEqual(
            compute_governance_priority(
                materiality_weight=2.0,
                selective_score=Score(2, 2, 0, 0, 10),
                fixed_score=Score(1, 2, 0, 0, 10),
                vote_score=Score(1, 2, 0, 0, 10),
                max_calls=20,
                min_accuracy=0.8,
            ),
            5.0,
            places=6,
        )
        # call_savings_ratio
        self.assertAlmostEqual(
            compute_governance_priority(
                materiality_weight=2.0,
                selective_score=Score(2, 2, 0, 0, 10),
                fixed_score=Score(2, 2, 0, 0, 20),
                vote_score=Score(2, 2, 0, 0, 10),
                max_calls=20,
                min_accuracy=0.8,
            ),
            4.0,
            places=6,
        )
        # flip_avoidance_rate
        self.assertAlmostEqual(
            compute_governance_priority(
                materiality_weight=2.0,
                selective_score=Score(1, 2, 0, 0, 10),
                fixed_score=Score(1, 2, 0, 1, 10),
                vote_score=Score(1, 2, 0, 0, 10),
                max_calls=20,
                min_accuracy=0.5,
            ),
            4.5,
            places=6,
        )
        # sla_gap
        self.assertAlmostEqual(
            compute_governance_priority(
                materiality_weight=2.0,
                selective_score=Score(1, 2, 0, 0, 10),
                fixed_score=Score(1, 2, 0, 0, 10),
                vote_score=Score(1, 2, 0, 0, 10),
                max_calls=20,
                min_accuracy=0.9,
            ),
            3.6,
            places=6,
        )
        # budget_overrun_ratio
        self.assertAlmostEqual(
            compute_governance_priority(
                materiality_weight=2.0,
                selective_score=Score(2, 2, 0, 0, 15),
                fixed_score=Score(2, 2, 0, 0, 15),
                vote_score=Score(2, 2, 0, 0, 10),
                max_calls=10,
                min_accuracy=0.8,
            ),
            3.5,
            places=6,
        )
        for bad_mat in (0.0, -1.0, 100.1, float("nan"), float("inf"), True, None):
            with self.assertRaises(ValueError):
                compute_governance_priority(
                    materiality_weight=bad_mat,  # type: ignore[arg-type]
                    selective_score=sc,
                    fixed_score=sc,
                    vote_score=sc,
                    max_calls=10,
                    min_accuracy=0.8,
                )
        for bad_sc in (None, "score", {"correct": 1}):
            with self.assertRaises(ValueError):
                compute_governance_priority(
                    materiality_weight=2.0,
                    selective_score=bad_sc,  # type: ignore[arg-type]
                    fixed_score=sc,
                    vote_score=sc,
                    max_calls=10,
                    min_accuracy=0.8,
                )
            with self.assertRaises(ValueError):
                compute_governance_priority(
                    materiality_weight=2.0,
                    selective_score=sc,
                    fixed_score=bad_sc,  # type: ignore[arg-type]
                    vote_score=sc,
                    max_calls=10,
                    min_accuracy=0.8,
                )
            with self.assertRaises(ValueError):
                compute_governance_priority(
                    materiality_weight=2.0,
                    selective_score=sc,
                    fixed_score=sc,
                    vote_score=bad_sc,  # type: ignore[arg-type]
                    max_calls=10,
                    min_accuracy=0.8,
                )
        for bad_mc in (0, -5, True, False, 1.5, None):
            with self.assertRaises(ValueError):
                compute_governance_priority(
                    materiality_weight=2.0,
                    selective_score=sc,
                    fixed_score=sc,
                    vote_score=sc,
                    max_calls=bad_mc,  # type: ignore[arg-type]
                    min_accuracy=0.8,
                )
        for bad_ma in (0.0, -0.1, 1.01, float("nan"), float("inf"), True, None):
            with self.assertRaises(ValueError):
                compute_governance_priority(
                    materiality_weight=2.0,
                    selective_score=sc,
                    fixed_score=sc,
                    vote_score=sc,
                    max_calls=10,
                    min_accuracy=bad_ma,  # type: ignore[arg-type]
                )

    def test_validation_and_defensive_copying(self):
        queues = list(build_compliance_queues(seed=5, validation_size=6, test_size=8))
        res = run_compliance_queue_audit(queues)
        res["queue_governance_ranking"].clear()
        res2 = run_compliance_queue_audit(queues)
        self.assertEqual(len(res2["queue_governance_ranking"]), 4)

        for bad_q in ({}, "abc", b"abc", range(2), []):
            with self.assertRaises(ValueError):
                run_compliance_queue_audit(bad_q)  # type: ignore[arg-type]
        # Duplicate queue IDs
        with self.assertRaises(ValueError):
            run_compliance_queue_audit([queues[0], queues[0]])
        # Cross-queue duplicate case IDs
        dup_case_queue = ComplianceQueueSpec(
            queue_id="other_queue",
            validation=queues[0].validation,
            test=queues[0].test,
            max_calls=100,
            min_accuracy=0.8,
            materiality_weight=2.0,
        )
        with self.assertRaises(ValueError):
            run_compliance_queue_audit([queues[0], dup_case_queue])

        c_val = (Case("cv1", Trace(("AAAAA",), True), "A"),)
        c_test = (Case("ct1", Trace(("AAAAA",), True), "A"),)
        for bad_calls in (0, -10, True, "10"):
            with self.assertRaises(ValueError):
                ComplianceQueueSpec("q", c_val, c_test, bad_calls, 0.8, 2.0)  # type: ignore[arg-type]
        for bad_acc in (0.0, -0.1, 1.1, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                ComplianceQueueSpec("q", c_val, c_test, 20, bad_acc, 2.0)  # type: ignore[arg-type]
        for bad_mat in (0.0, -1.0, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                ComplianceQueueSpec("q", c_val, c_test, 20, 0.8, bad_mat)  # type: ignore[arg-type]


class BenchmarkAndOracleTests(unittest.TestCase):
    def test_benchmark_schema_determinism_and_10_seed_honesty(self):
        r1 = run_benchmarks(runs=2, seed=42)
        r2 = run_benchmarks(runs=2, seed=42)
        self.assertEqual(r1["seed"], 42)
        self.assertEqual(r1["runs"], 2)
        self.assertEqual(len(r1["benchmarks"]), 3)

        for b1, b2 in zip(r1["benchmarks"], r2["benchmarks"]):
            self.assertEqual(b1["slug"], b2["slug"])
            self.assertEqual(b1["quality_metrics"], b2["quality_metrics"])
            self.assertTrue(b1["quality_metrics"]["oracle_verified"])
            self.assertGreater(b1["mean_ms"], 0.0)
            self.assertGreater(b1["p50_ms"], 0.0)
            self.assertGreaterEqual(b1["p95_ms"], b1["p50_ms"])
            self.assertGreater(b1["ops_per_sec"], 0.0)
            self.assertGreaterEqual(b1["peak_memory_kb"], 5.0)
            self.assertGreater(
                b1["peak_memory_kb"], b1["baseline"]["vote_only"]["peak_memory_kb"]
            )
            for bname in (
                "vote_only",
                "fixed_debate",
                "selective_direct",
                "selective_no_verifier",
                "selective_ungated",
            ):
                self.assertIn(bname, b1["baseline"])
                self.assertGreater(b1["baseline"][bname]["mean_ms"], 0.0)
                self.assertGreater(b1["baseline"][bname]["peak_memory_kb"], 0.0)
        comp_qm = r1["benchmarks"][2]["quality_metrics"]
        self.assertEqual(
            comp_qm["selected_thresholds"],
            {
                "aml_screening": 4,
                "content_policy": 4,
                "kyc_onboarding": 3,
                "payments_fraud": 4,
            },
        )

        # Verify honesty and exact empirical call-reduction envelope across seeds 0..9
        clin_crs: list[float] = []
        ci_crs: list[float] = []
        comp_crs: list[float] = []
        for s in range(10):
            c = run_clinical_triage_routing(seed=s)
            ci = run_ci_flaky_triage(seed=s)
            comp = run_compliance_queue_audit(seed=s)

            cp = c["policies"]
            self.assertGreater(cp["selective"]["accuracy"], cp["vote"]["accuracy"])
            self.assertGreater(cp["selective"]["accuracy"], cp["fixed"]["accuracy"])
            self.assertGreater(
                cp["selective"]["accuracy"], cp["selective_no_verifier"]["accuracy"]
            )
            self.assertGreater(
                cp["selective"]["accuracy"], cp["selective_ungated"]["accuracy"]
            )
            self.assertLess(cp["selective"]["calls"], cp["fixed"]["calls"])
            self.assertLess(cp["selective"]["harmful_flips"], cp["fixed"]["harmful_flips"])
            self.assertLess(
                cp["selective"]["harmful_flips"], cp["selective_ungated"]["harmful_flips"]
            )

            cip = ci["default_summary"]["policies"]
            ci_by_lim = {row["limit"]: row for row in ci["limit_sweep"]}
            self.assertGreater(cip["selective"]["accuracy"], cip["vote"]["accuracy"])
            self.assertGreater(cip["selective"]["accuracy"], cip["fixed"]["accuracy"])
            self.assertGreater(
                cip["selective"]["accuracy"], cip["selective_no_verifier"]["accuracy"]
            )
            self.assertGreater(
                cip["selective"]["accuracy"], cip["selective_ungated"]["accuracy"]
            )
            self.assertLess(cip["selective"]["calls"], cip["fixed"]["calls"])
            self.assertLess(cip["selective"]["harmful_flips"], cip["fixed"]["harmful_flips"])
            self.assertLess(
                cip["selective"]["harmful_flips"], cip["selective_ungated"]["harmful_flips"]
            )
            self.assertGreater(
                ci_by_lim[3]["policies"]["selective"]["accuracy"],
                ci_by_lim[2]["policies"]["selective"]["accuracy"],
            )

            cop = comp["portfolio_policies"]
            self.assertGreater(cop["selective"]["accuracy"], cop["vote"]["accuracy"])
            self.assertGreater(cop["selective"]["accuracy"], cop["fixed"]["accuracy"])
            self.assertGreater(
                cop["selective"]["accuracy"], cop["selective_no_verifier"]["accuracy"]
            )
            self.assertGreater(
                cop["selective"]["accuracy"], cop["selective_ungated"]["accuracy"]
            )
            self.assertLess(cop["selective"]["calls"], cop["fixed"]["calls"])
            self.assertLess(cop["selective"]["harmful_flips"], cop["fixed"]["harmful_flips"])
            self.assertLess(
                cop["selective"]["harmful_flips"], cop["selective_ungated"]["harmful_flips"]
            )

            clin_crs.append(c["operational_impact"]["call_reduction_pct"])
            ci_crs.append(ci["default_summary"]["call_reduction_pct"])
            comp_crs.append(comp["portfolio_impact"]["call_reduction_pct"])

        # Guard README empirical 10-seed call-reduction envelopes to exact 1-decimal endpoints
        all_crs = clin_crs + ci_crs + comp_crs
        self.assertEqual(round(min(all_crs), 1), 14.5)
        self.assertEqual(round(max(all_crs), 1), 55.6)
        self.assertEqual(round(min(clin_crs), 1), 14.5)
        self.assertEqual(round(max(clin_crs), 1), 52.1)
        self.assertEqual(round(sum(clin_crs) / len(clin_crs), 1), 44.0)
        self.assertEqual(round(min(ci_crs), 1), 30.1)
        self.assertEqual(round(max(ci_crs), 1), 48.2)
        self.assertEqual(round(sum(ci_crs) / len(ci_crs), 1), 38.7)
        self.assertEqual(round(min(comp_crs), 1), 42.8)
        self.assertEqual(round(max(comp_crs), 1), 55.6)
        self.assertEqual(round(sum(comp_crs) / len(comp_crs), 1), 51.7)

        # Invalid runs/seed rejection
        for bad_runs in (0, -1, True, False, 1.5, None):
            with self.assertRaises(ValueError):
                run_benchmarks(runs=bad_runs, seed=42)  # type: ignore[arg-type]
        for bad_seed in (True, False, 1.5, "42", None):
            with self.assertRaises(ValueError):
                run_benchmarks(runs=2, seed=bad_seed)  # type: ignore[arg-type]

    def test_baselines_are_not_strawmen(self):
        _, test_enc = build_clinical_triage_dataset(seed=42, validation_size=8, test_size=12)
        test_cases = tuple(e.case for e in test_enc)

        vote_decs = run_vote_only_baseline(test_cases, limit=2)
        self.assertEqual(len(vote_decs), len(test_cases))
        for case, dec in zip(test_cases, vote_decs):
            self.assertEqual(dec.revisions, 0)
            self.assertEqual(dec.calls, PANEL)
            self.assertEqual(dec.reason, "initial vote")
            self.assertEqual(dec.answer, tally(case.trace.rounds[0])[0])

        fixed_decs = run_fixed_debate_baseline(test_cases, limit=2)
        for case, dec in zip(test_cases, fixed_decs):
            expected_rev = min(2, len(case.trace.rounds) - 1)
            self.assertEqual(dec.revisions, expected_rev)
            self.assertEqual(dec.calls, PANEL * (expected_rev + 1))
            self.assertEqual(dec.answer, tally(case.trace.rounds[expected_rev])[0])
            expected_reason = "round limit" if expected_rev == 2 else "trace exhausted"
            self.assertEqual(dec.reason, expected_reason)

        no_ver_decs = run_no_verifier_baseline(test_cases, limit=2, threshold=4)
        for case, dec in zip(test_cases, no_ver_decs):
            self.assertEqual(dec.revisions, 0)
            self.assertEqual(dec.calls, PANEL)
            self.assertEqual(dec.reason, "no verifier")
            self.assertEqual(dec.answer, tally(case.trace.rounds[0])[0])

        ungated_decs = run_ungated_selective_baseline(test_cases, limit=2, threshold=4)
        direct_decs = run_direct_selective_baseline(test_cases, limit=2, threshold=4)
        for case, udec, ddec in zip(test_cases, ungated_decs, direct_decs):
            self.assertEqual(
                udec, replay(Trace(case.trace.rounds, True), "selective", 2, 4)
            )
            self.assertNotEqual(udec.reason, "no verifier")
            self.assertEqual(ddec, replay(case.trace, "selective", 2, 4))

        # Verify ungated ablation suffers harmful flips on unverified drift that gated selective blocks
        drift_case = Case("drift-1", Trace(("AAABB", "BBBBA", "BBBBB"), False), "A")
        self.assertEqual(
            run_direct_selective_baseline((drift_case,), limit=2, threshold=4)[0],
            Decision("A", 0, 5, "no verifier"),
        )
        self.assertEqual(
            run_ungated_selective_baseline((drift_case,), limit=2, threshold=4)[0],
            Decision("B", 1, 10, "consensus"),
        )

        # Non-Case elements must raise ValueError (never AttributeError) across all 5 baselines
        for fn in (
            run_vote_only_baseline,
            run_fixed_debate_baseline,
            run_no_verifier_baseline,
            run_ungated_selective_baseline,
            run_direct_selective_baseline,
        ):
            with self.assertRaises(ValueError):
                fn(["not-a-case"])  # type: ignore[list-item]
            with self.assertRaises(ValueError):
                fn([None])  # type: ignore[list-item]

    def test_direct_oracle_helpers_accept_valid_and_reject_tampered(self):
        self.assertEqual(independent_plurality("BBACA"), ("A", 2))
        self.assertEqual(independent_plurality("EDCBA"), ("A", 1))

        val_cases = (
            Case("ov-1", Trace(("AAABB", "BBBBA", "BBBBB"), True), "B"),
            Case("ov-2", Trace(("AAAAB", "BBBBA", "BBBBB"), True), "A"),
        )
        test_cases = (
            Case("ot-1", Trace(("AAAAB", "BBBBA", "BBBBB"), True), "A"),
            Case("ot-2", Trace(("BBCCA", "AAAAB", "AAAAA"), True), "A"),
            Case("ot-3", Trace(("AAABB", "BBBBA", "BBBBB"), False), "A"),
        )
        selected, _, results = benchmark(val_cases, test_cases, limit=2)
        self.assertEqual(selected, 4)

        # Valid oracle checks pass
        sel_truth = verify_replay_invariants(
            test_cases, results["selective"], "selective", limit=2, threshold=4
        )
        self.assertEqual(sel_truth["correct"], 3)
        self.assertEqual(sel_truth["calls"], 20)
        verify_policy_score_dict(
            test_cases, results["selective"], sel_truth, "selective", limit=2, threshold=4
        )
        verify_calibration_and_non_leakage(
            val_cases, test_cases, 4, results["selective"], limit=2
        )
        leak_check = verify_label_non_leakage(val_cases, test_cases, 2, 4, results)
        self.assertTrue(leak_check["verified"])

        # Negative path 1: tampered Decision answer
        tampered_answer = (replace(results["selective"][0], answer="Z"),) + results["selective"][1:]
        with self.assertRaises(RuntimeError):
            verify_replay_invariants(
                test_cases, tampered_answer, "selective", limit=2, threshold=4
            )

        # Negative path 2: bypassed verifier gate on ot-3 (verifier=False)
        bypassed_gate = results["selective"][:2] + (Decision("B", 1, 10, "consensus"),)
        with self.assertRaises(RuntimeError):
            verify_replay_invariants(
                test_cases, bypassed_gate, "selective", limit=2, threshold=4
            )

        # Negative path 3: tampered reported score dictionary
        tampered_score = dict(sel_truth, calls=sel_truth["calls"] - 5)
        with self.assertRaises(RuntimeError):
            verify_policy_score_dict(
                test_cases, results["selective"], tampered_score, "selective", limit=2, threshold=4
            )
        tampered_acc = dict(sel_truth, accuracy=0.5)
        with self.assertRaises(RuntimeError):
            verify_policy_score_dict(
                test_cases, results["selective"], tampered_acc, "selective", limit=2, threshold=4
            )
        # Reject bool and float type confusion for integer counts in verify_policy_score_dict
        single_c = (Case("sc-1", Trace(("AAAAA",), True), "A"),)
        single_d = (Decision("A", 0, 5, "consensus"),)
        for bad_score in (
            {"correct": True, "total": 1, "corrections": 0, "harmful_flips": 0, "calls": 5, "accuracy": 1.0},
            {"correct": 1, "total": True, "corrections": 0, "harmful_flips": 0, "calls": 5, "accuracy": 1.0},
            {"correct": 1, "total": 1, "corrections": False, "harmful_flips": 0, "calls": 5, "accuracy": 1.0},
            {"correct": 1, "total": 1, "corrections": 0, "harmful_flips": False, "calls": 5, "accuracy": 1.0},
            {"correct": 1, "total": 1, "corrections": 0, "harmful_flips": 0, "calls": 5.0, "accuracy": 1.0},
        ):
            with self.assertRaises(RuntimeError):
                verify_policy_score_dict(
                    single_c, single_d, bad_score, "selective", limit=2, threshold=4
                )

        # Reject non-Case / non-Decision inputs with ValueError (never AttributeError)
        with self.assertRaises(ValueError):
            verify_calibration_and_non_leakage(["not-a-case"], single_c, 4, single_d, limit=2)  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            verify_calibration_and_non_leakage(single_c, ["not-a-case"], 4, single_d, limit=2)  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            verify_calibration_and_non_leakage(single_c, single_c, 4, ["not-a-decision"], limit=2)  # type: ignore[list-item]

        # Negative path 4: wrong calibration threshold
        with self.assertRaises(RuntimeError):
            verify_calibration_and_non_leakage(
                val_cases, test_cases, 5, results["selective"], limit=2
            )

        # Negative path 5: invalid oracle parameters and tampered payloads across all 3 slugs
        clin_res = run_clinical_triage_routing(seed=42)
        self.assertTrue(
            verify_use_case_oracle("clinical_triage_routing", clin_res, seed=42)["verified"]
        )
        for bad_cost in (float("nan"), float("inf"), float("-inf"), "0.012", True, False, -0.01, 0.0):
            with self.assertRaises(ValueError):
                verify_use_case_oracle(
                    "clinical_triage_routing",
                    clin_res,
                    seed=42,
                    cost_per_call_usd=bad_cost,  # type: ignore[arg-type]
                )
        for bad_lat in (float("nan"), float("inf"), "420.0", True, -1.0, 0.0):
            with self.assertRaises(ValueError):
                verify_use_case_oracle(
                    "clinical_triage_routing",
                    clin_res,
                    seed=42,
                    latency_ms_per_round=bad_lat,  # type: ignore[arg-type]
                )

        bad_clin_calls = json.loads(json.dumps(clin_res))
        bad_clin_calls["policies"]["selective"]["calls"] -= 5
        with self.assertRaises(RuntimeError):
            verify_use_case_oracle("clinical_triage_routing", bad_clin_calls, seed=42)

        bad_clin_impact = json.loads(json.dumps(clin_res))
        bad_clin_impact["operational_impact"]["calls_saved_vs_fixed"] = 9999
        with self.assertRaises(RuntimeError):
            verify_use_case_oracle("clinical_triage_routing", bad_clin_impact, seed=42)

        bad_clin_reasons = json.loads(json.dumps(clin_res))
        bad_clin_reasons["reason_counts"]["consensus"] += 1
        with self.assertRaises(RuntimeError):
            verify_use_case_oracle("clinical_triage_routing", bad_clin_reasons, seed=42)

        bad_clin_ranking = json.loads(json.dumps(clin_res))
        bad_clin_ranking["escalation_ranking"][-1] = dict(bad_clin_ranking["escalation_ranking"][0])
        with self.assertRaises(RuntimeError):
            verify_use_case_oracle("clinical_triage_routing", bad_clin_ranking, seed=42)

        bad_clin_rev_esc = json.loads(json.dumps(clin_res))
        bad_clin_rev_esc["escalation_ranking"].reverse()
        for idx, row in enumerate(bad_clin_rev_esc["escalation_ranking"]):
            row["escalation_score"] = round(100.0 - idx * 0.5, 6)
        with self.assertRaises(RuntimeError):
            verify_use_case_oracle("clinical_triage_routing", bad_clin_rev_esc, seed=42)

        bad_clin_acuity = json.loads(json.dumps(clin_res))
        bad_clin_acuity["escalation_ranking"][0]["predicted_acuity"] = (
            "E" if bad_clin_acuity["escalation_ranking"][0]["predicted_acuity"] != "E" else "A"
        )
        with self.assertRaises(RuntimeError):
            verify_use_case_oracle("clinical_triage_routing", bad_clin_acuity, seed=42)

        bad_clin_reason_row = json.loads(json.dumps(clin_res))
        bad_clin_reason_row["escalation_ranking"][0]["reason"] = "initial vote"
        with self.assertRaises(RuntimeError):
            verify_use_case_oracle("clinical_triage_routing", bad_clin_reason_row, seed=42)

        bad_clin_review_flag = json.loads(json.dumps(clin_res))
        bad_clin_review_flag["escalation_ranking"][0]["needs_clinician_review"] = (
            not bad_clin_review_flag["escalation_ranking"][0]["needs_clinician_review"]
        )
        with self.assertRaises(RuntimeError):
            verify_use_case_oracle("clinical_triage_routing", bad_clin_review_flag, seed=42)

        bad_clin_cal = json.loads(json.dumps(clin_res))
        bad_clin_cal["calibration"]["majority"]["accuracy"] = 0.0001
        with self.assertRaises(RuntimeError):
            verify_use_case_oracle("clinical_triage_routing", bad_clin_cal, seed=42)

        bad_clin_diag = json.loads(json.dumps(clin_res))
        del bad_clin_diag["policies"]["oracle-only"]["diagnostic_only"]
        with self.assertRaises(RuntimeError):
            verify_use_case_oracle("clinical_triage_routing", bad_clin_diag, seed=42)

        bad_clin_leak = json.loads(json.dumps(clin_res))
        bad_clin_leak["label_leakage_check"]["verified"] = False
        with self.assertRaises(RuntimeError):
            verify_use_case_oracle("clinical_triage_routing", bad_clin_leak, seed=42)

        bad_clin_lat = json.loads(json.dumps(clin_res))
        bad_clin_lat["policies"]["selective"]["mean_latency_ms"] = 0.001
        with self.assertRaises(RuntimeError):
            verify_use_case_oracle("clinical_triage_routing", bad_clin_lat, seed=42)

        bad_clin_lvr = json.loads(json.dumps(clin_res))
        bad_clin_lvr["lab_verified_rate"] = 0.0
        with self.assertRaises(RuntimeError):
            verify_use_case_oracle("clinical_triage_routing", bad_clin_lvr, seed=42)

        bad_clin_flagged = json.loads(json.dumps(clin_res))
        bad_clin_flagged["clinician_review_flagged_count"] = 9999
        with self.assertRaises(RuntimeError):
            verify_use_case_oracle("clinical_triage_routing", bad_clin_flagged, seed=42)

        bad_clin_slug = json.loads(json.dumps(clin_res))
        bad_clin_slug["slug"] = "tampered"
        with self.assertRaises(RuntimeError):
            verify_use_case_oracle("clinical_triage_routing", bad_clin_slug, seed=42)

        bad_clin_seed = json.loads(json.dumps(clin_res))
        bad_clin_seed["seed"] = 999
        with self.assertRaises(RuntimeError):
            verify_use_case_oracle("clinical_triage_routing", bad_clin_seed, seed=42)

        ci_res = run_ci_flaky_triage(seed=42)
        self.assertTrue(
            verify_use_case_oracle("ci_flaky_triage", ci_res, seed=42)["verified"]
        )
        bad_ci_default_calls = json.loads(json.dumps(ci_res))
        bad_ci_default_calls["default_summary"]["calls_saved_vs_fixed"] = 9999
        with self.assertRaises(RuntimeError):
            verify_use_case_oracle("ci_flaky_triage", bad_ci_default_calls, seed=42)

        bad_ci_default_trace_ex = json.loads(json.dumps(ci_res))
        bad_ci_default_trace_ex["default_summary"]["stopping_reasons"]["selective"][
            "trace exhausted"
        ] = 99
        with self.assertRaises(RuntimeError):
            verify_use_case_oracle("ci_flaky_triage", bad_ci_default_trace_ex, seed=42)

        bad_ci_lim1 = json.loads(json.dumps(ci_res))
        bad_ci_lim1["limit_sweep"][1]["policies"]["selective"]["accuracy"] = 0.999999
        with self.assertRaises(RuntimeError):
            verify_use_case_oracle("ci_flaky_triage", bad_ci_lim1, seed=42)

        bad_ci_lim3 = json.loads(json.dumps(ci_res))
        bad_ci_lim3["limit_sweep"][3]["policies"]["selective"]["calls"] = 5
        with self.assertRaises(RuntimeError):
            verify_use_case_oracle("ci_flaky_triage", bad_ci_lim3, seed=42)

        bad_ci_cat_empty = json.loads(json.dumps(ci_res))
        bad_ci_cat_empty["category_risk_ranking"] = []
        with self.assertRaises(RuntimeError):
            verify_use_case_oracle("ci_flaky_triage", bad_ci_cat_empty, seed=42)

        bad_ci_cat_rev = json.loads(json.dumps(ci_res))
        bad_ci_cat_rev["category_risk_ranking"].reverse()
        bad_ci_cat_rev["category_risk_ranking"][0]["harmful_flip_exposure"] = -999.0
        with self.assertRaises(RuntimeError):
            verify_use_case_oracle("ci_flaky_triage", bad_ci_cat_rev, seed=42)

        bad_ci_run_rev = json.loads(json.dumps(ci_res))
        bad_ci_run_rev["run_exposure_ranking"].reverse()
        bad_ci_run_rev["run_exposure_ranking"][0]["run_exposure"] = float("nan")
        with self.assertRaises(RuntimeError):
            verify_use_case_oracle("ci_flaky_triage", bad_ci_run_rev, seed=42)

        bad_ci_to = json.loads(json.dumps(ci_res))
        bad_ci_to["timed_out_count"] = 9999
        with self.assertRaises(RuntimeError):
            verify_use_case_oracle("ci_flaky_triage", bad_ci_to, seed=42)

        bad_ci_cal = json.loads(json.dumps(ci_res))
        bad_ci_cal["limit_sweep"][2]["calibration"]["supermajority"]["calls"] = 1
        bad_ci_cal["default_summary"]["calibration"]["supermajority"]["calls"] = 1
        with self.assertRaises(RuntimeError):
            verify_use_case_oracle("ci_flaky_triage", bad_ci_cal, seed=42)

        bad_ci_leak = json.loads(json.dumps(ci_res))
        bad_ci_leak["label_leakage_check"]["verified"] = False
        with self.assertRaises(RuntimeError):
            verify_use_case_oracle("ci_flaky_triage", bad_ci_leak, seed=42)

        comp_res = run_compliance_queue_audit(seed=42)
        self.assertTrue(
            verify_use_case_oracle("compliance_queue_audit", comp_res, seed=42)["verified"]
        )
        bad_comp_port_pol = json.loads(json.dumps(comp_res))
        bad_comp_port_pol["portfolio_policies"]["selective"]["accuracy"] = 0.999999
        bad_comp_port_pol["portfolio_policies"]["selective"]["calls"] = 50
        with self.assertRaises(RuntimeError):
            verify_use_case_oracle("compliance_queue_audit", bad_comp_port_pol, seed=42)

        bad_comp_port_imp = json.loads(json.dumps(comp_res))
        bad_comp_port_imp["portfolio_impact"]["total_calls_saved_vs_fixed"] = 1960
        bad_comp_port_imp["portfolio_impact"]["call_reduction_pct"] = 97.5124
        with self.assertRaises(RuntimeError):
            verify_use_case_oracle("compliance_queue_audit", bad_comp_port_imp, seed=42)

        bad_comp_dup_queue = json.loads(json.dumps(comp_res))
        bad_comp_dup_queue["queue_governance_ranking"] = [
            bad_comp_dup_queue["queue_governance_ranking"][0]
        ] * 4
        with self.assertRaises(RuntimeError):
            verify_use_case_oracle("compliance_queue_audit", bad_comp_dup_queue, seed=42)

        bad_comp_tc = json.loads(json.dumps(comp_res))
        bad_comp_tc["queue_governance_ranking"][0]["threshold_comparison"]["majority"][
            "within_budget"
        ] = not bad_comp_tc["queue_governance_ranking"][0]["threshold_comparison"]["majority"][
            "within_budget"
        ]
        with self.assertRaises(RuntimeError):
            verify_use_case_oracle("compliance_queue_audit", bad_comp_tc, seed=42)

        bad_comp_rev = json.loads(json.dumps(comp_res))
        bad_comp_rev["queue_governance_ranking"].reverse()
        with self.assertRaises(RuntimeError):
            verify_use_case_oracle("compliance_queue_audit", bad_comp_rev, seed=42)

        bad_comp_nan = json.loads(json.dumps(comp_res))
        bad_comp_nan["queue_governance_ranking"][0]["governance_priority"] = float("nan")
        with self.assertRaises(RuntimeError):
            verify_use_case_oracle("compliance_queue_audit", bad_comp_nan, seed=42)

        bad_comp_neg = json.loads(json.dumps(comp_res))
        bad_comp_neg["queue_governance_ranking"][0]["governance_priority"] = -999.0
        with self.assertRaises(RuntimeError):
            verify_use_case_oracle("compliance_queue_audit", bad_comp_neg, seed=42)

        bad_comp_meta = json.loads(json.dumps(comp_res))
        bad_comp_meta["queue_governance_ranking"][0]["min_accuracy"] = 0.01
        with self.assertRaises(RuntimeError):
            verify_use_case_oracle("compliance_queue_audit", bad_comp_meta, seed=42)

        bad_comp_mat = json.loads(json.dumps(comp_res))
        bad_comp_mat["queue_governance_ranking"][0]["materiality_weight"] = 0.01
        with self.assertRaises(RuntimeError):
            verify_use_case_oracle("compliance_queue_audit", bad_comp_mat, seed=42)

        bad_comp_cov = json.loads(json.dumps(comp_res))
        bad_comp_cov["queue_governance_ranking"][0]["verifier_coverage"] = 0.0
        with self.assertRaises(RuntimeError):
            verify_use_case_oracle("compliance_queue_audit", bad_comp_cov, seed=42)

        bad_comp_leak = json.loads(json.dumps(comp_res))
        bad_comp_leak["queue_governance_ranking"][0]["label_leakage_check"]["verified"] = False
        with self.assertRaises(RuntimeError):
            verify_use_case_oracle("compliance_queue_audit", bad_comp_leak, seed=42)

        # Negative path 6: leaky baseline results fail verify_label_non_leakage
        leaky_results = dict(results)
        leaky_results["selective"] = tampered_answer
        with self.assertRaises(RuntimeError):
            verify_label_non_leakage(val_cases, test_cases, 2, 4, leaky_results)

        # Independent oracle decision check on oracle-only
        oracle_dec = independent_replay_decision(
            Trace(("AAABB", "BBBAA", "BBBBB"), True),
            "oracle-only",
            limit=2,
            truth="A",
        )
        self.assertEqual(oracle_dec, oracle_only(Trace(("AAABB", "BBBAA", "BBBBB"), True), "A", 2))

    def test_caller_safe_tracemalloc_watermark_and_non_tracing_cleanup(self):
        prior_tracing = tracemalloc.is_tracing()
        try:
            # Part 1: Caller already has tracemalloc active with prior 2 MiB transient peak + 512 KiB live buffer
            if not tracemalloc.is_tracing():
                tracemalloc.start()
            transient = bytearray(2 * 1024 * 1024)
            transient_peak = tracemalloc.get_traced_memory()[1]
            del transient
            gc.collect()
            live_buffer = bytearray(512 * 1024)

            report = run_benchmarks(runs=2, seed=42)

            self.assertEqual(report["memory_measurement_mode"], "active_caller_retained_delta")
            self.assertTrue(tracemalloc.is_tracing())
            self.assertGreaterEqual(tracemalloc.get_traced_memory()[1], transient_peak)
            for entry in report["benchmarks"]:
                self.assertGreaterEqual(entry["peak_memory_kb"], 5.0)
                self.assertLess(entry["peak_memory_kb"], 500.0)
                self.assertGreater(
                    entry["peak_memory_kb"], entry["baseline"]["vote_only"]["peak_memory_kb"]
                )
                for bstats in entry["baseline"].values():
                    self.assertGreater(bstats["peak_memory_kb"], 0.0)
                    self.assertLess(bstats["peak_memory_kb"], 500.0)
            # Direct measurement responsiveness check while caller tracing is active
            buf_active, measured_active = _measure_memory_bytes(lambda: bytearray(128 * 1024))
            self.assertEqual(len(buf_active), 128 * 1024)
            self.assertGreaterEqual(measured_active, 64 * 1024)
            del buf_active
            del live_buffer

            # Part 2: When caller is NOT tracing, run_benchmarks leaves tracemalloc stopped
            tracemalloc.stop()
            self.assertFalse(tracemalloc.is_tracing())
            buf_inactive, measured_inactive = _measure_memory_bytes(
                lambda: bytearray(128 * 1024)
            )
            self.assertEqual(len(buf_inactive), 128 * 1024)
            self.assertGreaterEqual(measured_inactive, 64 * 1024)
            self.assertFalse(tracemalloc.is_tracing())
            del buf_inactive

            report2 = run_benchmarks(runs=2, seed=42)
            self.assertEqual(report2["memory_measurement_mode"], "peak")
            self.assertFalse(tracemalloc.is_tracing())
            self.assertEqual(
                [b["quality_metrics"] for b in report["benchmarks"]],
                [b["quality_metrics"] for b in report2["benchmarks"]],
            )
            for entry in report2["benchmarks"]:
                self.assertGreaterEqual(entry["peak_memory_kb"], 5.0)
                self.assertLess(entry["peak_memory_kb"], 500.0)
                self.assertGreater(
                    entry["peak_memory_kb"], entry["baseline"]["vote_only"]["peak_memory_kb"]
                )
        finally:
            if prior_tracing and not tracemalloc.is_tracing():
                tracemalloc.start()
            elif not prior_tracing and tracemalloc.is_tracing():
                tracemalloc.stop()


class CliAndHashSeedDeterminismTests(unittest.TestCase):
    def test_use_cases_cli_json_and_hashseed_invariance(self):
        proc1 = subprocess.run(
            [sys.executable, "-B", "-m", "use_cases", "--json", "--seed", "42"],
            cwd=REPO_ROOT,
            env=_clean_env("1"),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        proc2 = subprocess.run(
            [sys.executable, "-B", "-m", "use_cases", "--json", "--seed", "42"],
            cwd=REPO_ROOT,
            env=_clean_env("42"),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        self.assertEqual(proc1.stdout, proc2.stdout)
        parsed = json.loads(proc1.stdout)
        self.assertIn("use_cases", parsed)
        self.assertEqual(
            [u["slug"] for u in parsed["use_cases"]],
            ["clinical_triage_routing", "ci_flaky_triage", "compliance_queue_audit"],
        )

    def test_benchmarks_cli_json_hashseed_invariance_and_invalid_args(self):
        proc1 = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "benchmarks.bench_use_cases",
                "--runs",
                "2",
                "--seed",
                "42",
                "--json",
            ],
            cwd=REPO_ROOT,
            env=_clean_env("1"),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        proc2 = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "benchmarks.bench_use_cases",
                "--runs",
                "2",
                "--seed",
                "42",
                "--json",
            ],
            cwd=REPO_ROOT,
            env=_clean_env("42"),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        d1 = json.loads(proc1.stdout)
        d2 = json.loads(proc2.stdout)
        self.assertEqual(
            [b["quality_metrics"] for b in d1["benchmarks"]],
            [b["quality_metrics"] for b in d2["benchmarks"]],
        )

        bad_proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "benchmarks.bench_use_cases",
                "--runs",
                "0",
            ],
            cwd=REPO_ROOT,
            env=_clean_env("1"),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertNotEqual(bad_proc.returncode, 0)


if __name__ == "__main__":
    unittest.main()
