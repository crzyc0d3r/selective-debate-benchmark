"""Calibrate stopping thresholds on one split and score independent cases."""
from dataclasses import dataclass
import json
from pathlib import Path

from .policies import Decision, Trace, THRESHOLDS, _limit, oracle_only, replay, tally


def _validate_cases(cases, label: str) -> tuple["Case", ...]:
    if not isinstance(cases, (tuple, list)) or not cases:
        raise ValueError(f"{label} must be a nonempty sequence of Case instances")
    items = tuple(cases)
    if any(not isinstance(item, Case) for item in items):
        raise ValueError(f"{label} must contain only Case instances")
    return items


def _validate_decisions(decisions) -> tuple[Decision, ...]:
    if not isinstance(decisions, (tuple, list)) or not decisions:
        raise ValueError("decisions must be a nonempty sequence of Decision instances")
    items = tuple(decisions)
    if any(not isinstance(item, Decision) for item in items):
        raise ValueError("decisions must contain only Decision instances")
    return items


@dataclass(frozen=True)
class Case:
    key: str
    trace: Trace
    truth: str

    def __post_init__(self):
        if not isinstance(self.key, str) or not self.key.strip():
            raise ValueError("case IDs must be nonempty strings")
        if not isinstance(self.trace, Trace):
            raise ValueError("trace must be a Trace instance")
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

    def __post_init__(self):
        for field_name in ("correct", "total", "corrections", "harmful_flips", "calls"):
            value = getattr(self, field_name)
            if type(value) is not int:
                raise ValueError(f"{field_name} must be an integer")
        if self.total <= 0:
            raise ValueError("total must be positive")
        if not 0 <= self.correct <= self.total:
            raise ValueError("correct must be between 0 and total")
        if not 0 <= self.corrections <= self.total:
            raise ValueError("corrections must be between 0 and total")
        if not 0 <= self.harmful_flips <= self.total:
            raise ValueError("harmful_flips must be between 0 and total")
        if self.corrections > self.correct:
            raise ValueError("corrections cannot exceed correct")
        if self.harmful_flips > self.total - self.correct:
            raise ValueError("harmful_flips cannot exceed total - correct")
        if self.calls < 0:
            raise ValueError("calls must be nonnegative")

    @property
    def accuracy(self) -> float:
        return self.correct / self.total


def read_cases(path: Path):
    if not isinstance(path, (Path, str)):
        raise ValueError("path must be a Path or string")
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("trace file root must be a JSON object")

    def split(name):
        if name not in data or not isinstance(data[name], list):
            raise ValueError(f"{name} split must be an array")
        result = []
        for row in data[name]:
            if not isinstance(row, dict):
                raise ValueError("each case entry must be a JSON object")
            for field in ("id", "rounds", "verifier", "truth"):
                if field not in row:
                    raise ValueError(f"missing required field '{field}' in {name} split")
            if not isinstance(row["rounds"], list):
                raise ValueError("rounds must be an array")
            trace = Trace(tuple(row["rounds"]), row["verifier"])
            result.append(Case(row["id"], trace, row["truth"]))
        return tuple(result)

    return split("validation"), split("test")


def score(cases: tuple[Case, ...], decisions: tuple[Decision, ...]) -> Score:
    case_tuple = _validate_cases(cases, "cases")
    decision_tuple = _validate_decisions(decisions)
    if len(case_tuple) != len(decision_tuple):
        raise ValueError("need one decision per case on a nonempty split")
    correct = corrections = harmful = calls = 0
    for case, decision in zip(case_tuple, decision_tuple):
        initial = tally(case.trace.rounds[0])[0] == case.truth
        final = decision.answer == case.truth
        correct += int(final)
        corrections += int(final and not initial)
        harmful += int(initial and not final)
        calls += decision.calls
    return Score(correct, len(case_tuple), corrections, harmful, calls)


def calibrate(validation: tuple[Case, ...], limit: int):
    val_tuple = _validate_cases(validation, "validation")
    _limit(limit)
    keys = [c.key for c in val_tuple]
    if len(set(keys)) != len(keys):
        raise ValueError("validation case IDs must be unique")
    scores = {}
    for p in THRESHOLDS.values():
        decisions = tuple(replay(c.trace, "selective", limit, p) for c in val_tuple)
        scores[p] = score(val_tuple, decisions)
    selected = min(scores, key=lambda p: (-scores[p].correct, scores[p].calls, p))
    return selected, scores


def benchmark(validation: tuple[Case, ...], test: tuple[Case, ...], limit: int = 2):
    val_tuple = _validate_cases(validation, "validation")
    test_tuple = _validate_cases(test, "test")
    _limit(limit)
    keys = [c.key for split in (val_tuple, test_tuple) for c in split]
    if len(set(keys)) != len(keys):
        raise ValueError("case IDs must be unique within and across splits")
    selected, calibration = calibrate(val_tuple, limit)
    results = {
        policy: tuple(replay(c.trace, policy, limit, selected) for c in test_tuple)
        for policy in ("vote", "fixed", "selective")
    }
    results["oracle-only"] = tuple(oracle_only(c.trace, c.truth, limit) for c in test_tuple)
    return selected, calibration, results
