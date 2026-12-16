"""Calibrate stopping thresholds on one split and score independent cases."""
from dataclasses import dataclass
import json
from pathlib import Path

from .policies import Decision, Trace, THRESHOLDS, oracle_only, replay, tally


@dataclass(frozen=True)
class Case:
    key: str
    trace: Trace
    truth: str

    def __post_init__(self):
        if not isinstance(self.key, str) or not self.key.strip():
            raise ValueError("case IDs must be nonempty strings")
        if (not isinstance(self.truth, str) or len(self.truth) != 1
                or not "A" <= self.truth <= "Z"):
            raise ValueError("truth must be a single uppercase A-Z letter")


@dataclass(frozen=True)
class Score:
    correct: int
    total: int
    corrections: int
    harmful_flips: int
    calls: int

    @property
    def accuracy(self):
        return self.correct / self.total


def read_cases(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    def split(name):
        result = []
        for row in data[name]:
            if not isinstance(row["rounds"], list):
                raise ValueError("rounds must be an array")
            trace = Trace(tuple(row["rounds"]), row["verifier"])
            result.append(Case(row["id"], trace, row["truth"]))
        return tuple(result)
    return split("validation"), split("test")


def score(cases: tuple[Case, ...], decisions: tuple[Decision, ...]) -> Score:
    if not cases or len(cases) != len(decisions):
        raise ValueError("need one decision per case on a nonempty split")
    correct = corrections = harmful = calls = 0
    for case, decision in zip(cases, decisions):
        initial = tally(case.trace.rounds[0])[0] == case.truth
        final = decision.answer == case.truth
        correct += final
        corrections += final and not initial
        harmful += initial and not final
        calls += decision.calls
    return Score(correct, len(cases), corrections, harmful, calls)


def calibrate(validation: tuple[Case, ...], limit: int):
    scores = {}
    for p in THRESHOLDS.values():
        decisions = tuple(replay(c.trace, "selective", limit, p) for c in validation)
        scores[p] = score(validation, decisions)
    selected = min(scores, key=lambda p: (-scores[p].correct, scores[p].calls, p))
    return selected, scores


def benchmark(validation: tuple[Case, ...], test: tuple[Case, ...], limit: int = 2):
    if not validation or not test:
        raise ValueError("validation and test must both be nonempty")
    keys = [c.key for split in (validation, test) for c in split]
    if len(set(keys)) != len(keys):
        raise ValueError("case IDs must be unique within and across splits")
    selected, calibration = calibrate(validation, limit)
    results = {
        policy: tuple(replay(c.trace, policy, limit, selected) for c in test)
        for policy in ("vote", "fixed", "selective")
    }
    results["oracle-only"] = tuple(oracle_only(c.trace, c.truth, limit) for c in test)
    return selected, calibration, results
