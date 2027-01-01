# KARSI-Corpus & KARSI-Bench

Public experiment dataset and three-track benchmark suite from [kernel-agent-rsi](https://github.com/err0r4eve3/kernel-agent-rsi), covering heterogeneous GPU kernel optimization (`sm_80`, `sm_89`, `gfx1100`, `xcore1000`, `xcore1020`, `xcore1500`), evaluator anti-cheat and timing-bias calibration, and multi-turn attribution trajectories.

## Directory Layout

| Path | Schema | Content |
|---|---|---|
| `dataset-catalog.json` | `karsi-bench-suite/v1` | Global summary counts, architecture breakdown, and SHA-256 track checksums |
| `public/runs.jsonl` | `karsi-corpus/v1` | Deduplicated campaigns and standalone evaluation batches (`record_kind`, `origin_regime`, `completeness_tier`, hardware, speedup, budget). `invalid` gives the reason why a run is no evidence |
| `public/steps.jsonl` | `karsi-corpus/v1` | Per-submission candidate evaluations, verdicts, the line that says why a kernel failed (`failure`), register/spill counters, and `blob_rel_path` links |
| `public/measurements.jsonl` | `karsi-corpus/v1` | Low-level paired ABBA timings, cold/warm cache flush protocols, and DVFS rank-reversal measurements |
| `public/blobs/sha256/` | Content-addressed | Exact SHA-256-verified kernel sources (`.py`, `.cu`, `.hip`, `.c`) referenced by `steps.jsonl` |
| `benchmarks/BENCH_MANIFEST.json` | `karsi-bench-suite/v1` | Integrity manifest for the three benchmark tracks |
| `benchmarks/calib-bench/calib_cases.jsonl` | Track 1 (`Calib-Bench`) | Evaluator oracle anti-cheat incidents and paired timing rank-reversal calibration cases |
| `benchmarks/campaign-bench/tasks.jsonl` | Track 2 (`Campaign-Bench`) | Multi-shape operator tasks (`core8` and `full`) with directional byte-floor lower bounds and empirical confirmed speedups |
| `benchmarks/evol-corpus/evol_trajectories.jsonl` | Track 3 (`Evol-Corpus`) | Uncontaminated `autonomous_agent` + `T_full` trajectories (`rlvr_confirmed`, `failure_recovery`, `kb_holdout_eval`) |

## Verification & Incremental Sync

From a checkout of `kernel-agent-rsi`, after `make build`:

```sh
# Check a clone of this repository, then build the three tracks again from its tables
./bin/kernel-agent-rsi bench suite --file /path/to/karsi-dataset --out-dir /path/to/karsi-dataset/benchmarks
# Maintainers only: publish the new runs of the local ledgers
./scripts/sync_github_dataset.sh
```
