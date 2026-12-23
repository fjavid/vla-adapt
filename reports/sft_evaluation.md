# Saved SFT checkpoint evaluated on Narval

On 2026-12-23, job `13068863` completed `0:0` in **222 seconds** on one A100.
All 23 runtime tests passed. The pinned 16-update action-expert checkpoint loaded
successfully, and both validation episodes reached the 300-tick deadline with
zero reward and no insertion success: **0/2**, matching the historical base result.
This verifies evaluation integration; it does not establish insertion competence
or a reliable success-rate estimate. No additional training or test episodes ran.

| Policy | Validation seed | Success | Ticks | Reward / discounted return | Clipped components |
| --- | ---: | --- | ---: | ---: | ---: |
| Base, job `12995555` | 200000 | no | 300 | 0 / 0 | 1 / 2400 |
| Base, job `12995555` | 200001 | no | 300 | 0 / 0 | 0 / 2400 |
| SFT update 16 | 200000 | no | 300 | 0 / 0 | 236 / 2400 |
| SFT update 16 | 200001 | no | 300 | 0 / 0 | 215 / 2400 |

Clipping increased from 1 to 451 of 4800 executed action components. Of the SFT
clips, 434 were gripper commands below -1, ten were arm joint 1, and seven were
arm joint 7. Maximum excess beyond the controller range was 0.12270 in normalized
controller-command units; gripper excess was at most 0.09598. All commands actually
sent to the controller were in [-1, 1]. The small training run has changed behavior,
but these outcomes do not demonstrate improved task performance. A larger task
training pilot should monitor this clipping as well as validation success.

## Loading and rollout checks

- All 190 action-expert tensors loaded and changed relative to the base after
  inference casting: 108 bf16 tensors and 82 fp32 tensors. Every copied value
  exactly matched its saved value cast to the native destination dtype.
- All 477 frozen vision/language parameter fingerprints remained unchanged;
  every model parameter stayed frozen for inference. Training optimizer and RNG
  states were not restored.
- On the first validation observation, identical sampling noise produced a
  maximum base/SFT action difference of **0.20663** before clipping. The actual
  first rollout proposal exactly matched the adapted prediction.
- The paired base prediction exactly reproduced the first ten issued actions
  in the historical base evaluation. Runtime package versions, seed/deadline
  settings, and reward/normalization/action manifest hashes also matched.
- Native deadline, collection-cutoff, and arranged-success diagnostics passed.
  The arranged fixture returned reward one and is excluded from policy results.
  There were 606 control ticks in total and no expert takeover or auto-reset.
- Retrieved traces passed state-continuity, initial/final observation, action
  bound, and clipping-count checks. Local code hashes matched the worker records.

The checkpoint was selected by a fixed 16-update budget before evaluation. It is
the reference output of training job `13000734`, not a validation-selected common
backbone. These two historical-versus-current episodes are a bounded comparison,
not a causal study. Source demonstrations lack reset/layout IDs, so scene
separation from training demonstrations remains unverified. M1 remains partial.

## Cost and provenance

The worker took 166.33 seconds, including 35.11 seconds for base loading and
18.55 seconds for SFT verification/copying. Sixty rollout inference calls took
11.57 seconds total (median 0.1925 s). Peak Torch allocated memory was 6.65 GiB,
excluding external simulator/renderer allocations; Slurm host MaxRSS was 29.08 GiB.

The checkpoint file SHA256 is
`3ae0bd90abe1b7068290c49f64dd493c4fc73850324dc5a48e8be4f623986419`.
[The pinned manifest](../manifests/insertion_sft_smoke_checkpoint.json) also records
its original base, training-contract hash, update count, and parameter-state hash.
The original base and SFT files were only read for staging to node-local storage.

Full reports, configuration, parameter ledger, checkpoint-loading evidence,
per-tick traces, and CSV are in `artifacts/evaluation-sft-13068863/`, copied locally
for review. Initial/final camera snapshots remain on Narval. Log/accounting are
`artifacts/evaluation-sft-13068863.log` and
`artifacts/evaluation-sft-13068863-accounting.txt`.
See [the run guide](../docs/sft_evaluation.md) for commands and loading semantics.

Claude independently reviewed implementation and final recorded evidence:
no blockers, ready to commit; zero review-driven fixes. The reviewer did not
inspect the remote checkpoint binaries/PNGs or rerun the job. Runtime assertions
and the local hash/trace checks supply those validation results.
