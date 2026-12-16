from dataclasses import replace
from pathlib import Path
import unittest

from debate.benchmark import Case, Score, benchmark, calibrate, read_cases, score
from debate.policies import Decision, Trace, oracle_only, replay, tally

DATA = Path(__file__).resolve().parents[1] / "debate" / "traces.json"


class PolicyTests(unittest.TestCase):
    def test_strong_vote_shields_harmful_flip(self):
        t = Trace(("AAAAB", "BBBBA", "BBBBB"), True)
        self.assertEqual(replay(t, "selective"), Decision("A", 0, 5, "consensus"))
        self.assertEqual(replay(t, "fixed"), Decision("B", 2, 15, "round limit"))

    def test_tie_break_is_independent_of_seats(self):
        self.assertEqual(tally("CABBA"), ("A", 2))
        self.assertEqual(tally("BBCAA"), ("A", 2))
        self.assertEqual(tally("EDCBA"), ("A", 1))

    def test_stop_at_first_stable_revision(self):
        t = Trace(("ABABC", "ABBBB", "AAAAA"), True)
        self.assertEqual(replay(t, "vote").answer, "A")
        self.assertEqual(replay(t, "selective"), Decision("B", 1, 10, "consensus"))

    def test_gate_does_not_affect_fixed_policy(self):
        t = Trace(("AABBC", "BBBBA"), False)
        self.assertEqual(replay(t, "selective"), Decision("A", 0, 5, "no verifier"))
        self.assertEqual(replay(t, "fixed").answer, "B")

    def test_three_thresholds(self):
        t = Trace(("AAABB", "ABBBB", "CCCCC"), True)
        results = [replay(t, "selective", threshold=p) for p in (3, 4, 5)]
        self.assertEqual([d.answer for d in results], ["A", "B", "C"])
        self.assertEqual([d.calls for d in results], [5, 10, 15])

    def test_exhausted_trace(self):
        t = Trace(("ABABC",), True)
        self.assertEqual(replay(t, "selective").reason, "trace exhausted")
        self.assertEqual(replay(t, "fixed").calls, 5)

    def test_limit_caps_revisions(self):
        t = Trace(("ABABC", "CCDDE", "FFFFF"), True)
        self.assertEqual(replay(t, "selective", 1), Decision("C", 1, 10, "round limit"))
        self.assertEqual(replay(t, "fixed", 0).calls, 5)

    def test_oracle_locks_seats_and_charges_only_revisions(self):
        t = Trace(("AAABB", "BBBAA", "BBBBB"), True)
        self.assertEqual(oracle_only(t, "A"), Decision("A", 1, 7, "all locked"))
        self.assertEqual(replay(t, "fixed").answer, "B")
        with self.assertRaises(ValueError):
            replay(t, "oracle-only")

    def test_invalid_input(self):
        for invalid in [(), ("ABCD",), ("AAAAA", "12345"), ("abcde",)]:
            with self.assertRaises(ValueError):
                Trace(invalid, True)
        with self.assertRaises(ValueError):
            Trace(("ABCDE",), "false")
        t = Trace(("ABCDE",), True)
        with self.assertRaises(ValueError):
            replay(t, "fixed", -1)
        with self.assertRaises(ValueError):
            replay(t, "selective", threshold=2)


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.validation, self.test = read_cases(DATA)

    def test_validation_selects_four(self):
        selected, results = calibrate(self.validation, 2)
        self.assertEqual(selected, 4)
        self.assertEqual(results[4].calls, 35)

    def test_calibration_prefers_fewer_calls_on_accuracy_ties(self):
        c = Case("v", Trace(("AAABB", "AAAAB", "AAAAA"), True), "A")
        selected, scores = calibrate((c,), 2)
        self.assertEqual(selected, 3)
        self.assertEqual([s.calls for s in scores.values()], [5, 10, 15])

    def test_test_labels_cannot_change_calibration_or_normal_decisions(self):
        p, cal, runs = benchmark(self.validation, self.test)
        altered = tuple(replace(c, truth="Z") for c in self.test)
        q, other_cal, other_runs = benchmark(self.validation, altered)
        self.assertEqual((p, cal), (q, other_cal))
        for policy in ("vote", "fixed", "selective"):
            self.assertEqual(runs[policy], other_runs[policy])
        self.assertNotEqual(runs["oracle-only"], other_runs["oracle-only"])

    def test_disjoint_nonempty_splits_required(self):
        with self.assertRaises(ValueError):
            benchmark(self.validation, self.validation[:1])
        with self.assertRaises(ValueError):
            benchmark((), self.test)

    def test_score_denominator_and_flips(self):
        _, _, results = benchmark(self.validation, self.test)
        self.assertEqual(score(self.test, results["selective"]), Score(5, 7, 2, 1, 55))
        self.assertEqual(score(self.test, results["fixed"]), Score(4, 7, 2, 2, 95))
        with self.assertRaises(ValueError):
            score(self.test, results["vote"][:-1])


if __name__ == "__main__":
    unittest.main()
