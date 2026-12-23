# Task: Full-training-split SFT pilot

Source: common task preparation and validation checkpoint selection in
`SPECS/vla_rl_research_implementation_plan.md`. Style: mvp.
Codex implements; Claude independently reviews.

## Declared experiment

`manifests/insertion_sft_pilot_plan.json` fixes the budget before outcomes:
1,000 fresh action-expert SFT updates from the pinned base, batch size one,
all 320 training episodes, frozen vision/language parameters and normalization,
native full-width flow-matching loss, and no tail-padded windows. Sample a random
complete window per episode visit, cycling through shuffled training episodes;
each episode is visited at least three times. Keep fp32 storage and gradient
checkpointing. Warm up AdamW for 50 updates to 2.5e-5, then cosine decay to 2.5e-6.

Save resumable checkpoints at 500/1000. Measure a fixed 16-window training probe
with identical noise/augmentations at base/500/1000 while preserving training RNG.
Evaluate base/500/1000 on the same ten validation seeds, with the existing
300-tick deadline and diagnostics. Choose the trained checkpoint with the most
validation successes, breaking ties by earlier step. Report base separately.
No test seeds or final research claims. Keep both fixed-budget checkpoints.

Budget: one A100, 64 GiB host RAM, 60 minutes; 1,200-second training worker,
three 480-second evaluation workers, and bounded staging. At most 9,030 simulator
ticks, two checkpoints totaling less than 12 GiB. Original assets/manifests,
upstream source, and portable agent setup remain unchanged. Runtime artifacts
stay ignored. The result is a provisional single-seed pilot.

## Batch 1: Pilot runner, fixed evaluation, and evidence

Status: complete

Implement deterministic episode-balanced sampling, scheduled learning rates,
training-only probes, checkpoint pins and resume counters, configurable pinned
evaluation with ten seeds, and a result/selection summary. Test sampling coverage,
learning-rate boundaries, evaluation labels/budgets, and selection/tie-breaking.
Obtain an independent implementation preflight review before the longer job.
Run the bounded experiment on Narval, inspect losses, success, clipping, resource
use and provenance, and obtain final evidence review before commit/push.

## Review history

Claude approved the implementation preflight with no blockers. Local 29-test
suite passed with six runtime-dependent skips, plus dry-run and shell syntax.
Before launch, two optional operational refinements were adopted: evaluation
caps increased from 420 to 480 seconds within the same allocation, and the
dataset overlay removed from evaluation PYTHONPATH. Claude approved both changes
in `artifacts/sft-pilot-amendment-review.json`. The original preflight is recorded
in `artifacts/sft-pilot-code-review.json`. Uploaded runtime files match local
SHA256s. Job `13070725` completed `0:0` in 1,686 seconds with all 29 runtime tests
passing. Exactly 1,000 updates covered all 320 training episodes. Fixed-probe
loss fell from 0.1012 to 0.0476. Base/500/1000 each scored 0/10; clipping was
41/489/2201 of 24,000 components. The declared tie-break selected 500, distinct
from final checkpoint 1000. All 9,018 ticks, source hashes, frozen parameters,
probe RNG checks, and local trace/selection checks passed. The result is
documented in `reports/sft_pilot.md`. Claude approved the final evidence review
with no blockers: ready to commit (`artifacts/sft-pilot-final-review.json`).
The report includes the reviewer's eligible-window derivation. A nonblocking
suggestion to explicitly reject SFT-loaded base rows in the reusable summary is
deferred; this run's base report was checked to be the original base policy.
No blocking review fixes have been needed.

## Acceptance

- [x] Local and runtime tests pass; preflight review approves implementation.
- [x] Exactly 1,000 updates run using training episodes only; both checkpoints persist.
- [x] Fixed training probes preserve RNG; losses/gradients and frozen invariance are recorded.
- [x] Base and both checkpoints finish the declared validation evaluations.
- [x] Selection follows the declared rule; final and selected checkpoints are distinguished.
- [x] Final evidence review passes; results/limits are documented and pushed.
