"""Run with python -m debate."""
import argparse
from pathlib import Path

from .benchmark import benchmark, read_cases, score
from .policies import THRESHOLDS


def main():
    parser = argparse.ArgumentParser(description="Replay five-agent debate policies")
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("traces.json"))
    parser.add_argument("--limit", type=int, default=2, help="maximum revision rounds")
    parser.add_argument("--detail", action="store_true", help="show each selective decision")
    args = parser.parse_args()
    try:
        validation, test = read_cases(args.input)
        selected, calibration, results = benchmark(validation, test, args.limit)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print("Validation")
    for name, p in THRESHOLDS.items():
        s = calibration[p]
        choice = "  selected" if selected == p else ""
        print(f"  {name:14} P={p}  {s.correct}/{s.total} correct  {s.calls} calls{choice}")
    print("\nTest split    Accuracy    Corrections    Harmful flips    Calls")
    for name, decisions in results.items():
        s = score(test, decisions)
        print(f"{name:12}  {s.accuracy:8.1%}    {s.corrections:11}    "
              f"{s.harmful_flips:13}    {s.calls:5}")
    print("Oracle-only uses the answer key and is for diagnosis only.")
    if args.detail:
        print("\nSelective decisions")
        for case, d in zip(test, results["selective"]):
            print(f"  {case.key:20} {d.answer}  truth {case.truth}  "
                  f"{d.revisions} revisions  {d.calls:2} calls  {d.reason}")


if __name__ == "__main__":
    main()
