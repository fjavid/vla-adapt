# Fixed evaluator validation

Narval A100 job `12995555` completed `0:0` in 145 seconds on 2026-12-22.
All 18 regression tests passed. The worker took 118.65 seconds, including 33.63
seconds to load the verified official π0.5 base checkpoint. PyTorch peak allocated
memory was 7,141,951,488 bytes; reserved was 7,316,963,328 bytes. These counters
exclude external simulator/renderer allocations. Slurm CPU MaxRSS was 31,479,032 KiB.

| Record | Ticks | End condition | Reward | Bootstrap allowed |
|---|---:|---|---:|---|
| Diagnostic native timeout | 3 | task deadline | 0 | no |
| Diagnostic collection cutoff | 2 | collection cutoff | 0 | yes |
| Arranged success fixture | 1 | native success | 1 | no |
| Frozen base, validation seed 200000 | 300 | task deadline | 0 | no |
| Frozen base, validation seed 200001 | 300 | task deadline | 0 | no |

There were 606 control ticks in total. Both actual policy episodes had no success;
the arranged scene is not a learned-policy result. Test seeds were not run.
All model parameters were frozen. RLT routing and expert takeover were disabled.
The native success predicate was unchanged, and train-only statistics were used.

The two episodes establish a working bounded evaluator, not a success-rate
estimate, insertion competence, replay validation, or full M1 completion. The
finite deadline is the proposed 30-second pilot value, not a tuned setting.
No real terminal-failure scenario was exercised; failure handling has a mock test.

Full results, resolved configurations, package/code/manifest hashes, and the
per-episode table are under `artifacts/evaluation-12995555/`. Each episode has a
tick trace and initial/final camera snapshots on Narval. JSON traces, reports,
and logs were retrieved locally; code hashes and state continuity were checked.
The checkpoint digest matches `upstream.lock.json`.

See [reward_contract.md](../docs/reward_contract.md) for seed ranges, semantics,
and commands. Claude independently reviewed code and runtime evidence: no blockers. The one-update learner probe is next.
