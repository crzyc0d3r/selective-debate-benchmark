# Selective debate benchmark

Five agents vote independently. Four choose the correct answer. Two rounds later, all five agree on the wrong answer. When should a system stop asking for revisions?

Replay the same ballots under three policies and measure both outcomes and cost. The included synthetic examples cover useful corrections, damaging revisions, a missing verifier and a truncated transcript. A separate oracle diagnostic illustrates the effect of locking correct answers.

## Run locally

Python 3.10+ is sufficient. No installation, network connection, model or API key is required.

```sh
python -m debate --detail
python -m unittest discover -v
```

To supply a new transcript and allow up to three revision rounds, run `python -m debate --input my-traces.json --limit 3`. Set the limit to zero to disable revisions. The default is two.

## How the comparison works

- **Vote** takes the most common initial answer. Ties go to the alphabetically first option.
- **Fixed** uses every available revision up to the limit. All five seats revise simultaneously.
- **Selective** requires an independent verifier signal before it permits any revisions. For eligible cases it stops as soon as the leading option has at least P supporters, including on the initial vote. The signal indicates that a trusted check is available. The policy never receives the correct answer.
- **Oracle-only** sees the answer key and freezes correct seats across rounds. This is a diagnostic with privileged information. Each frozen seat costs zero additional calls.

The validation split selects among strict majority (3), supermajority (4) and unanimity (5). The highest accuracy wins, with ties settled by fewer calls and then the lower threshold. The benchmark fixes that choice before scoring the test set.

```mermaid
flowchart TD
    V["Validation cases"] --> C["Compare three thresholds"]
    C --> P["Select P"]
    P --> S["Selective replay"]
    T["Unlabeled test traces"] --> S
    T --> B["Vote and fixed replay"]
    T --> O["Oracle diagnostic"]
    K["Test answer key"] --> O
    K --> R["Score decisions"]
    S --> R
    B --> R
    O --> R
```

## Read the results

The included validation cases select P = 4. The following counts come from seven synthetic test cases with the default limit. A correction changes an initially wrong decision to a correct one. A harmful flip does the reverse. Calls count individual agent responses including the initial five.

| Policy | Correct | Corrections | Harmful flips | Calls |
|---|---:|---:|---:|---:|
| Vote | 4/7 | 0 | 0 | 35 |
| Fixed | 4/7 | 2 | 2 | 95 |
| Selective | 5/7 | 2 | 1 | 55 |
| Oracle-only | 7/7 | 3 | 0 | 59 |

Selective replay saves 40 calls compared with fixed replay on these examples. It also misses the repair in `stable-error`, where four initial votes support a wrong answer. These examples demonstrate policy behavior. They cannot establish general performance or estimate token cost. Recorded revisions stay fixed even in the oracle diagnostic, so changes to earlier votes cannot influence future generated content.

## Trace format

Use a JSON object with nonempty `validation` and `test` arrays. Assign unique IDs across both splits. Each five-letter ballot uses uppercase A–Z options in persistent seat order. The first ballot is independent. Later ballots record synchronized revisions. Set the boolean verifier signal from information available before examining labels, such as whether the task has an executable check.

```json
{
  "validation": [
    {"id":"cal-1","rounds":["AAABB","BBBBA"],"verifier":true,"truth":"B"}
  ],
  "test": [
    {"id":"eval-1","rounds":["ABABC","ABBBB","AAAAA"],"verifier":true,"truth":"B"}
  ]
}
```

## Code map

| Path | Responsibility |
|---|---|
| `debate/__init__.py` | Declares the replay package. |
| `debate/policies.py` | Validates ballots, makes decisions and isolates oracle logic. |
| `debate/benchmark.py` | Reads the two splits, checks IDs, calibrates P and computes scores. |
| `debate/traces.json` | Supplies the reproducible validation and test examples. |
| `debate/__main__.py` | Parses CLI options and prints aggregate and per-case results. |
| `tests/__init__.py` | Enables standard test discovery from the repository root. |
| `tests/test_benchmark.py` | Checks stopping, tie handling, costs, oracle isolation and label leakage. |

## References

- [Consensus Without Verification](https://arxiv.org/abs/2612.20577) motivates the stability threshold and verifier gate.
- [Voting or Consensus?](https://arxiv.org/abs/2502.19130) and its [decision protocol implementations](https://github.com/lkaesberg/decision-protocols) inform the agreement thresholds.
- [Debate or Vote](https://arxiv.org/abs/2508.17536) motivates the locked-vote oracle diagnostic.
