# Task: Evaluate the saved SFT smoke checkpoint

Source: common task-checkpoint preparation in
`SPECS/vla_rl_research_implementation_plan.md`. Style: mvp.
Codex implements; Claude independently reviews.

## Scope

- Pin the reference update-16 checkpoint from Narval job `13000734`, selected by
  fixed update budget, not validation performance. Preserve the checkpoint,
  original base, upstream source, and frozen manifests.
- Load only its action-expert parameters into native `Pi0Eval`. Verify file,
  training-contract, parameter-state, base, and normalization hashes and matching
  model configuration. Preserve native selective bf16/fp32 inference dtypes used
  by the previous base evaluation. Do not restore training RNG or optimizer state.
- Verify exact copying after dtype conversion and unchanged frozen parameters.
  On the first validation observation, compare base and adapted predictions with
  identical sampling noise, then restart the episode RNG for the actual rollout.
- Run the existing three native diagnostics and the same validation seeds
  200000/200001 with 300-tick deadlines, no takeover, and no auto-reset.
  At most 610 control ticks, one A100, 64 GiB host RAM, 20-minute allocation.
  No training updates, test seeds, checkpoint selection, or larger experiment.
- Report success, return, duration, action clipping, checkpoint provenance, and
  resource use. Two episodes are a bounded check, not a success-rate study.

## Batch 1: Checkpoint loader and bounded evaluation

Status: passed

Implement pinned loading and evaluator integration, test configuration rejection
and parameter copying/dtype preservation, and expose a local dry-run. Run tests
and the bounded Narval job. Compare with the historical base evaluation, preserve
per-tick evidence, update status/docs, and obtain an independent Claude review
before the authorized commit/push and Narval sync.

## Review history

Claude approved the Codex implementation preflight with no blockers and zero
review-driven fixes (`artifacts/sft-evaluation-code-review.json`). Local checks
passed: 23 tests, 18 passing and five runtime-dependent skips; dry-run and shell
syntax passed. Narval job `13068863` then completed `0:0` in 222 seconds, with all
23 tests and native diagnostics passing. All 190 copied tensors changed after
casting; all 477 frozen tensors stayed unchanged. Paired predictions differed
and the first rollout proposal matched exactly. Both validation episodes ended
at the 300-tick deadline with zero success. Claude independently reviewed final
code and runtime evidence: no blockers, ready to commit; zero review-driven fixes
(`artifacts/sft-evaluation-runtime-review.json`). Both preflight observations
(first-proposal reproducibility and the count of changed post-cast tensors)
were resolved by the actual runtime checks.

## Acceptance

- [x] Local checks and Narval runtime tests pass.
- [x] Actual checkpoint loads with exact post-cast copying and frozen invariance.
- [x] Same-noise predictions change and match the first real rollout proposal.
- [x] Diagnostics and two validation episodes complete with recorded outcomes.
- [x] Independent review passes and limitations are documented.
