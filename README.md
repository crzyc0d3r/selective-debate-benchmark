# Selective debate benchmark

Five agents vote independently. Four choose the correct answer. Two rounds later, all five agree on the wrong answer. When should a system stop asking for revisions?

Replay the same ballots under three policies and measure both outcomes and cost. The included synthetic examples cover useful corrections, damaging revisions, a missing verifier and a truncated transcript. A separate oracle diagnostic illustrates the effect of locking correct answers.

## Run locally

Python 3.10+ is sufficient. No installation, network connection, model or API key is required.

```sh
python -m debate --detail
python -m use_cases
python -m benchmarks.bench_use_cases --runs 20 --seed 42
python -m unittest discover -s tests -v
```

To supply a new transcript and allow up to three revision rounds, run `python -m debate --input my-traces.json --limit 3`. Set the limit to zero to disable revisions. The default is two.

## How the comparison works

- **Vote** takes the most common initial answer. Ties go to the alphabetically first option.
- **Fixed** uses every available revision up to the limit. All five seats revise simultaneously.
- **Selective** requires an independent verifier signal before it permits any revisions. For eligible cases it stops as soon as the leading option has at least $`P`$ supporters, including on the initial vote. The signal indicates that a trusted check is available. The policy never receives the correct answer.
- **Oracle-only** sees the answer key and freezes correct seats across rounds. This is a diagnostic with privileged information. Each frozen seat costs zero additional calls.

The validation split selects among strict majority (3), supermajority (4) and unanimity (5). The highest accuracy wins, with ties settled by fewer calls and then the lower threshold. The benchmark fixes that choice before scoring the test set.

![Validation selects a debate threshold. Three policies replay test traces, while the answer key is reserved for scoring and an oracle diagnostic.](docs/architecture.svg)

## Read the results

The included validation cases select $`P = 4`$. The following counts come from seven synthetic test cases with the default limit. A correction changes an initially wrong decision to a correct one. A harmful flip does the reverse. Calls count individual agent responses including the initial five.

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

## Practical Use Cases

Three standalone operational scenarios in `use_cases/` exercise `debate.policies` (`Trace`, `Decision`, `tally`, `replay`, `oracle_only`) and `debate.benchmark` (`Case`, `Score`, `calibrate`, `score`, `benchmark`) end to end. Like `debate/traces.json`, all three use-case datasets are **synthetic, seeded operational simulations** built from archetype-sampled five-agent ballot traces modeling realistic selective-debate regimes (useful corrections, herd-pressure flips, missing verifiers, persistent disagreement, and truncated timeouts) rather than empirical production logs:

1. **Clinical Triage & Lab-Verifier Gate Routing** (`use_cases/clinical_triage_routing.py`): Five diagnostic agents assign emergency acuity codes (`A`–`E`) with acuity-aligned symptom clusters. Encounters with structured lab panels (`verifier=True`) trigger selective revision rounds when split, while unstructured intake-only encounters (`verifier=False`) halt at round 0 (`no verifier`). Calibrates $`P`$ on a held-out validation cohort, verifies test-label non-leakage, compares against vote, fixed, verifier-disabled, and ungated ablations, computes cost/latency/flip savings and oracle headroom, and ranks encounters by observable clinician escalation risk.
2. **CI Failure Triage with Round-Limit Sweep & Timeout Handling** (`use_cases/ci_flaky_triage.py`): Five incident-triage agents classify CI build failures (`A`–`E`) across reproducible test suites (`verifier=True`), non-deterministic infra outages (`verifier=False`), late round-3 recoveries, and slow-agent timeouts (`len(rounds) < 3`, triggering `trace exhausted`). Sweeps revision caps `limits=(0, 1, 2, 3)` to expose the `limit=2` vs. `limit=3` accuracy-cost frontier, reports stopping-reason distributions (`initial vote`, `consensus`, `no verifier`, `round limit`, `trace exhausted`), compares against verifier-disabled and ungated ablations, and ranks failure categories and runs by harmful-flip exposure.
3. **Multi-Queue Compliance Governance & Call-Budget Calibration** (`use_cases/compliance_queue_audit.py`): Multi-tenant review queues (`payments_fraud`, `aml_screening`, `content_policy`, `kyc_onboarding`) with heterogeneous verifier coverage, per-queue call budgets (`max_calls`), and accuracy SLAs (`min_accuracy`). Calibrates each queue independently on disjoint splits, evaluates all three stopping criteria (`majority=3`, `supermajority=4`, `unanimity=5`) against budget and SLA constraints, verifies non-leakage and oracle separation, and ranks queues by materiality-weighted, volume-normalized governance priority.

Run all three scenarios (human-readable or structured JSON):

```sh
python -m use_cases --seed 42
python -m use_cases --json --seed 42
```

## Benchmarks

`benchmarks/bench_use_cases.py` runs timed offline benchmarks on these synthetic, seeded operational simulations alongside five direct test-split replay baselines and an independent ground-truth oracle verifier that recomputes ballots, replay invariants, calibration selection, stopping-reason counts, per-queue threshold comparisons, pooled portfolio totals, operational impact deltas, and label non-leakage directly from raw traces:

- **`vote_only`**: round-0 independent plurality vote (always 5 calls/case).
- **`fixed_debate`**: synchronous debate up to the round limit, ignoring the verifier signal.
- **`selective_direct`**: direct test-split selective replay using calibrated thresholds (for apples-to-apples latency/memory comparison against the other direct replay baselines, separate from full-workflow calibration and ranking overhead).
- **`selective_no_verifier`**: sanity ablation forcing `verifier=False` on every trace, verifying collapse to round-0 voting (`no verifier` stopping reason; identical answers, accuracy, and call counts to `vote_only`).
- **`selective_ungated`**: controlled test-split ablation forcing `verifier=True` on every test trace while holding $`P`$ fixed at the verifier-calibrated threshold, directly isolating the contribution of the verifier gate from early stopping at threshold $`P`$.

```sh
python -m benchmarks.bench_use_cases --runs 20 --seed 42
python -m benchmarks.bench_use_cases --runs 20 --seed 42 --json
```

Results from `python -m benchmarks.bench_use_cases --runs 20 --seed 42 --json` (timings measure the full Python workflow including validation calibration, replay, non-leakage verification, and ranking; call counts reflect total five-agent inference calls on the test split):

| Use Case | Test Cases | Calibrated $`P`$ | Selective Acc | Vote Acc | Fixed Acc | Ungated Acc | No-Verifier Acc | Oracle Acc | Selective vs Fixed Calls | Flips Avoided (vs Fixed / Ungated) | Mean ms | P95 ms | Peak KB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `clinical_triage_routing` | 48 | 4 | 89.6% | 52.1% | 56.2% | 70.8% | 52.1% | 100.0% | 375 vs 700 (-46.4%) | 15 / 9 | 5.866 | 5.956 | 103.1 |
| `ci_flaky_triage` (`limit=2`) | 50 | 4 | 90.0% | 40.0% | 48.0% | 72.0% | 40.0% | 100.0% | 420 vs 695 (-39.6%) | 16 / 9 | 15.251 | 15.413 | 170.8 |
| `compliance_queue_audit` (4 queues) | 144 | 3–4 | 91.7% | 55.6% | 56.2% | 72.9% | 55.6% | 99.3% | 980 vs 2010 (-51.2%) | 55 / 27 | 19.654 | 20.080 | 131.2 |

In `compliance_queue_audit` (`seed=42`), per-queue calibrated thresholds are emitted in `quality_metrics.selected_thresholds` (`kyc_onboarding: 3`; `aml_screening`, `content_policy`, `payments_fraud: 4`). In `ci_flaky_triage` (`seed=42`), extending the cap from `limit=2` to `limit=3` recovers late round-3 trajectories, raising selective accuracy from `90.0%` (`420` calls) to `94.0%` (`430` calls).

Direct test-split replay baselines (`--runs 20 --seed 42`, with pre-constructed verifier-disabled/ungated traces outside the timed replay loops and per-queue limits/calibrated thresholds for compliance):

| Use Case | `vote_only` Mean ms (Peak KB) | `fixed_debate` Mean ms (Peak KB) | `selective_direct` Mean ms (Peak KB) | `selective_no_verifier` Mean ms (Peak KB) | `selective_ungated` Mean ms (Peak KB) |
|---|---:|---:|---:|---:|---:|
| `clinical_triage_routing` | 0.160 (6.4) | 0.358 (6.4) | 0.231 (6.4) | 0.168 (6.4) | 0.249 (6.4) |
| `ci_flaky_triage` | 0.170 (6.6) | 0.363 (6.6) | 0.257 (6.6) | 0.180 (6.6) | 0.277 (6.6) |
| `compliance_queue_audit` | 0.491 (17.4) | 1.039 (17.4) | 0.647 (17.5) | 0.516 (17.5) | 0.709 (17.5) |

Across ten independent seeds (`seed=0..9`) on these synthetic cohorts, selective debate strictly outperforms `vote_only`, `fixed_debate`, `selective_no_verifier`, and `selective_ungated` in accuracy on all 30 runs while using fewer agent calls than fixed debate and avoiding harmful flips relative to both fixed debate and ungated selective debate. Observed per-seed call reductions versus fixed debate span **14.5%–55.6%** overall: `clinical_triage_routing` saves **14.5%–52.1%** (mean **44.0%**; `seed=5` calibrates $`P = 5`$ on validation for 14.5% call savings while the other nine seeds calibrate $`P = 4`$ and save **44.8%–52.1%**), `ci_flaky_triage` (`limit=2`) saves **30.1%–48.2%** (mean **38.7%**; `limit=3` strictly improves accuracy over `limit=2` on all 10 seeds), and `compliance_queue_audit` saves **42.8%–55.6%** (mean **51.7%**).

## Code map

| Path | Responsibility |
|---|---|
| `debate/__init__.py` | Declares the replay package. |
| `debate/policies.py` | Validates ballots, makes decisions and isolates oracle logic. |
| `debate/benchmark.py` | Reads the two splits, checks IDs, calibrates $`P`$ and computes scores. |
| `debate/traces.json` | Supplies the reproducible validation and test examples. |
| `debate/__main__.py` | Parses CLI options and prints aggregate and per-case results. |
| `docs/architecture.svg` | Architecture diagram illustrating validation calibration, replay policies, and oracle separation. |
| `use_cases/__init__.py` | Exports operational use-case datasets, runners and metadata registry. |
| `use_cases/__main__.py` | CLI runner supporting human-readable and `--json` output. |
| `use_cases/_validation.py` | Shared strict input validation, defensive copying and non-leakage checks. |
| `use_cases/clinical_triage_routing.py` | Clinical acuity triage routing with lab-verifier gating and escalation ranking. |
| `use_cases/ci_flaky_triage.py` | CI failure triage with round-limit sweeps, timeouts and flip-exposure ranking. |
| `use_cases/compliance_queue_audit.py` | Multi-queue compliance calibration against call budgets and accuracy SLAs. |
| `benchmarks/__init__.py` | Exports benchmark runners, fair baselines and independent oracle verifiers. |
| `benchmarks/bench_use_cases.py` | Offline timing, caller-safe memory profiling and oracle-verified benchmarking CLI. |
| `tests/__init__.py` | Enables standard test discovery from the repository root. |
| `tests/test_benchmark.py` | Checks stopping, tie handling, costs, oracle isolation and label leakage. |
| `tests/test_use_cases.py` | Tests use cases, counter-lexicographic rankings, baselines, oracle guards and tracemalloc safety. |

## References

- [Consensus Without Verification](https://arxiv.org/abs/2612.20577) motivates the stability threshold and verifier gate.
- [Voting or Consensus?](https://arxiv.org/abs/2502.19130) and its [decision protocol implementations](https://github.com/lkaesberg/decision-protocols) inform the agreement thresholds.
- [Debate or Vote](https://arxiv.org/abs/2508.17536) motivates the locked-vote oracle diagnostic.
