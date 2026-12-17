"""Ballot policies operate on unlabeled transcripts. The oracle is separate."""
from collections import Counter
from dataclasses import dataclass

PANEL = 5
THRESHOLDS = {"majority": 3, "supermajority": 4, "unanimity": 5}


def _validate_ballot(ballot: str) -> None:
    if (not isinstance(ballot, str) or len(ballot) != PANEL
            or any(not "A" <= answer <= "Z" for answer in ballot)):
        raise ValueError("each ballot must contain five uppercase A-Z letters")


def _validate_truth(truth: str) -> None:
    if (not isinstance(truth, str) or len(truth) != 1
            or not "A" <= truth <= "Z"):
        raise ValueError("truth must be a single uppercase A-Z letter")


@dataclass(frozen=True)
class Trace:
    rounds: tuple[str, ...]
    verifier: bool

    def __post_init__(self):
        if type(self.verifier) is not bool:
            raise ValueError("verifier must be true or false")
        if not isinstance(self.rounds, tuple) or not self.rounds:
            raise ValueError("at least the initial ballot is required")
        for ballot in self.rounds:
            _validate_ballot(ballot)


@dataclass(frozen=True)
class Decision:
    answer: str
    revisions: int
    calls: int
    reason: str

    def __post_init__(self):
        _validate_truth(self.answer)
        if type(self.revisions) is not int or self.revisions < 0:
            raise ValueError("revisions must be a nonnegative integer")
        if type(self.calls) is not int or self.calls < 0:
            raise ValueError("calls must be a nonnegative integer")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("reason must be a nonempty string")


def tally(ballot: str) -> tuple[str, int]:
    """Break plurality ties in lexical order, independent of the seat order."""
    _validate_ballot(ballot)
    counts = Counter(ballot)
    winner = min(counts, key=lambda key: (-counts[key], key))
    return winner, counts[winner]


def _limit(value: int):
    if type(value) is not int or value < 0:
        raise ValueError("limit must be a nonnegative integer")


def replay(trace: Trace, policy: str, limit: int = 2, threshold: int = 4) -> Decision:
    """Only inspect an arriving round if the previous round authorized it."""
    if not isinstance(trace, Trace):
        raise ValueError("trace must be a Trace instance")
    _limit(limit)
    if policy not in ("vote", "fixed", "selective"):
        raise ValueError("unknown policy")
    if policy == "selective" and (
        type(threshold) is not int or threshold not in THRESHOLDS.values()
    ):
        raise ValueError("threshold must be 3, 4, or 5")
    for index, ballot in enumerate(trace.rounds):
        answer, count = tally(ballot)
        if policy == "vote":
            reason = "initial vote"
        elif policy == "selective" and not trace.verifier:
            reason = "no verifier"
        elif policy == "selective" and count >= threshold:
            reason = "consensus"
        elif index >= limit:
            reason = "round limit"
        elif index + 1 == len(trace.rounds):
            reason = "trace exhausted"
        else:
            continue
        return Decision(answer, index, PANEL * (index + 1), reason)
    raise AssertionError("empty trace")


def oracle_only(trace: Trace, truth: str, limit: int = 2) -> Decision:
    """Diagnostic only. Lock correct seats, charge calls for unresolved seats."""
    if not isinstance(trace, Trace):
        raise ValueError("trace must be a Trace instance")
    _validate_truth(truth)
    _limit(limit)
    ballot = trace.rounds[0]
    calls = PANEL
    revisions = 0
    for next_ballot in trace.rounds[1:limit + 1]:
        unresolved = PANEL - ballot.count(truth)
        if not unresolved:
            break
        calls += unresolved
        revisions += 1
        ballot = "".join(old if old == truth else new
                         for old, new in zip(ballot, next_ballot))
    reason = "all locked" if ballot.count(truth) == PANEL else "oracle replay ended"
    return Decision(tally(ballot)[0], revisions, calls, reason)
