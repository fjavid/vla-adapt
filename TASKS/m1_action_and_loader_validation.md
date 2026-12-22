# Task: Validate the action interface and training data loader

## Source spec

`SPECS/vla_rl_research_implementation_plan.md`, sections 6.1–6.3, T02 and the
episode-partition/window part of T03. Continue from demonstration validation.

## Overall goal

Establish the physical meaning of the eight controller inputs, verify native
normalization and chunk execution, and validate a partition-aware native data
loader before any fine-tuning.

## Global constraints

- Style: `mvp`. Codex implements; Claude independently reviews each batch.
- Preserve pinned RLinf, checkpoint weights, source demonstrations, and frozen
  split/normalization manifests. No training, success-rate claim, or full M1 claim.
- Use actual controller limits and installed native transforms, not guessed units.
- GPU checks: one environment, at most 100 control ticks, 15-minute Slurm cap.
- CPU loader checks: bounded representative batches plus all episode boundaries;
  no data fitting or tuning using held-out episodes.
- Keep the validated inference environment intact if loader dependencies conflict;
  use a separate environment/overlay and record exact dependencies.

## Batches

### Batch 1: Action contract and native execution checks

Status: passed

Scope: a bounded action-validation worker/job, tests, `docs/action_contract.md`,
a serialized contract manifest, and M1 evidence updates.

Implementation steps:

1. Inspect controller names, bounds, frequencies, joint order/units, and gripper
   mapping. Check positive joint commands and opening/closing in the simulator.
2. Exercise native quantile normalization, 9/8 to 32 padding, image transforms,
   and output unnormalization/truncation using the frozen training statistics.
3. Compare a fixed ten-action reference chunk through the project's per-tick loop
   and RLinf's `chunk_step`, from matching resets. Check states, rewards, terminal
   flags, controller targets, and early truncation without executing a suffix.
4. Record measured evidence, source/package hashes, and all unsupported claims.

Validation: local budget/terminal regression tests, native transform checks,
and an actual one-GPU Narval job. Independent review before the next batch.

### Batch 2: Native loader partition and window checks

Status: passed

Scope: native LeRobot/OpenPI loader integration for the frozen episode partitions,
minimal runtime preparation, CPU validation, focused tests, and documentation.

Implementation steps:

1. Inspect and pin compatible native loader dependencies without replacing the
   proven inference packages. Reuse original data without editing it.
2. Apply whole-episode selections before constructing action windows. Keep source
   episode IDs and native end-of-episode padding semantics explicit.
3. Check raw native windows against source actions at every episode boundary;
   check transformed batches, image masks/token shapes, and train-stat selection.
4. Run bounded CPU checks, record dependency/source provenance and remaining gates.

Validation: disjoint partition membership, native action windows never using a
different episode, correct padding, representative transformed batches, and
independent review. No learner update in this task.

Read-only source finding for implementation: LeRobot 0.3.3 supports this v2.1
dataset, but its `_get_query_indices` indexes episode boundary arrays with the
original episode ID even when `episodes=` filtered those arrays. Preserve the
complete native dataset's original indices and select partition frame indices
with `torch.utils.data.Subset` before lazy `__getitem__` window construction.
Use native OpenPI dataset/transforms/loader components around that selection;
do not modify LeRobot/RLinf or renumber source episodes. A separate loader package
overlay is needed because datasets 3.6.0 requires older fsspec than the inference
runtime. The inference environment must remain unchanged.

## Review history

- 2026-12-22: Codex implemented the action probe; Claude's static review found
  no implementation blockers. Runtime evidence review remains pending.

- 2026-12-22: Claude reviewed corrected action code and successful job `12992534`,
  including full traces and prior failures. No blockers, ready to commit.

- 2026-12-22: Claude reviewed the native loader implementation and successful
  job `12993229`, including partitions, padding, normalization, and dependencies.
  No blockers, ready to commit; zero review-driven fixes.

## Validation history

- GPU job `12988748`: all 13 regression tests and native transform checks passed;
  the first arm-target assertion failed. The probe retained controller objects
  across resets, but this task rebuilds the robot every single-environment reset.
  Refresh controller references after reset and within each recorded step.
- GPU job `12990368`: direct runtime copy hit its 180-second staging cap before
  the corrected probe ran. The first run also spent substantial time in shared-
  filesystem I/O waits. Prepare a reusable runtime archive in a bounded CPU job
  and unpack that archive on compute nodes to avoid many shared-file operations.
- CPU job `12990691` was canceled after identifying slow reads of generated
  `__pycache__` files; its dependent GPU job `12992128` was canceled while pending.
  The incomplete archive was preserved. CPU job `12992508` rebuilds the archive
  excluding regenerable `.pyc` caches; GPU job `12992534` depends on successful
  packing. Two focused local regressions cover controller replacement and the
  control-tick cap; 12 local tests pass, with three data-runtime tests skipped.

- CPU packaging job `12992508` completed in 6m55s. GPU job `12992534`
  completed in 1m30s, exit 0:0, with all 15 tests passing. Its probe used 53
  physical ticks, passed both parity checks with zero error, and completed in
  50.35s. Claude reviewed final runtime evidence: no blockers; zero review-driven fixes.

## Final acceptance criteria

Loader runtime: first submission `12993206` was canceled during source hashing
after inspection showed OpenPI's PyTorch observation uses BCHW images, unlike
RLinf's inference BHWC route. The initial probe source was preserved under
`artifacts/loader-validation-initial.py`. Corrected job `12993229` passed all 1,200 windows and three batches in 91s,
with all 16 tests passing. Native actions/state are float64; images are float32
BCHW. Zero error against explicit frozen-stat normalization. Source hashes match.
Claude reviewed the loader implementation and final runtime evidence: no
blockers, ready to commit; zero review-driven fixes.

- [x] Action contract and native execution checks pass on Narval.
- [x] Native loader preserves frozen partitions and episode boundaries.
- [x] Runtime requirements, evidence, and remaining M1 work are documented.
- [x] Both batches pass independent review and are ready for authorized commit/push.
