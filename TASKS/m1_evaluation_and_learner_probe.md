# Task: Fixed evaluation and one learner update

Source: `SPECS/vla_rl_research_implementation_plan.md`, T04 and the bounded
learner profiling gate in section 16. Continue from validated action/loader paths.
Style: mvp. Codex implements; Claude independently reviews each batch.

## Constraints

- Preserve pinned RLinf, official base weights, source demonstrations, and frozen
  split/statistics. Keep generated outputs under ignored `artifacts/`.
- Fixed nominal task: native instantaneous success, reward one at first success,
  zero otherwise; stop on success/failure or the proposed 300-tick task deadline.
- Reserve disjoint online development/validation/test reset seeds before runs.
  Do not run test episodes or claim layout separation from source demonstrations.
- Diagnostic fixtures are separate from policy evaluation. Report collection
  cutoffs separately from task deadlines; only cutoffs permit bootstrapping.
- GPU evaluation: at most 610 ticks, two validation episodes, one A100, 20 minutes.
- Learner probe: one training example and one optimizer update, bounded allocation;
  record precision, parameter ownership, loss/gradients, memory/time, and changes.
  Start from native SFT loss with RLT disabled. Use the native `freeze_vlm()` action-expert-only scope in fp32 with gradient
  checkpointing, native full-width flow-matching SFT loss, and one AdamW update. No competence claim,
  full training run, RL-target validation, or full M1 claim follows from this probe.
- Commit/push independently reviewed changes under standing user authorization.

## Batch 1: Reward contract and fixed evaluator

Status: passed

Freeze seed and reward manifests. Implement a bounded, single-environment frozen
base evaluator with per-tick traces, episode summaries, endpoint observations,
independent per-episode sampling RNG, source/contract hashes, and no auto-reset.
Test hand-computed discounted returns, first-success cancellation, task deadline
versus collection cutoff, and final observation preservation. On Narval, exercise
an arranged native-success fixture, a short native deadline, and a cutoff, then
run two full nominal validation episodes. Independently review code and evidence.

## Batch 2: Bounded native SFT learner probe

Status: passed

Inspect native SFT entry points and optimizer ownership. Reuse training-only
data and frozen stats, explicitly handle input dtype/layout and repeat-tail
targets. Run exactly one native loss/backward/optimizer update with declared
parameter scope. Check finite nonzero gradients, intended parameter changes,
frozen parameter invariance, and unchanged source weights. Record peak memory,
phase times, package versions, and limitations. Independently review and update
M1 evidence. Do not start this implementation before Batch 1 passes review.

## Review and validation history

- GPU job `12995555` completed `0:0` in 145 seconds. All 18 tests and native
  diagnostics passed. Two validation episodes reached the 300-tick deadline,
  with no success or reward; the separate arranged fixture returned reward one.
  606 total ticks. Source hashes and per-tick state continuity were verified.
  Claude independently reviewed the evaluator and final job evidence: no blockers;
  zero review-driven fixes.

- GPU job `12995724` completed `0:0` in 167s. All 19 tests passed. One native
  SFT update changed all 190 intended trainable tensors (430,098,464 parameters)
  and preserved all 477 frozen tensors (2,923,335,408 parameters). Loss changed
  from 0.174536 to 0.089459 with the same example/RNG; source checkpoint unchanged.
  Peak measured allocated GPU memory: 17.41 GiB. Claude independently reviewed code and final evidence: no blockers;
  zero review-driven fixes.

## Acceptance

- [x] Fixed seeds and reward/termination semantics are recorded and tested.
- [x] Native diagnostics and two frozen-base validation episodes are recorded.
- [x] One bounded native learner update is profiled, with parameter ownership checked.
- [x] Both batches pass independent review; docs/report are ready for authorized
  commit/push and Narval synchronization.
