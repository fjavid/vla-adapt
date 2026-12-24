# SFT failure diagnosis: offline findings and prepared replay

Updated 2026-12-24. Analysis of the saved 30 policy episodes from job `13070725`
suggests that grasp acquisition or retention deserves inspection before increasing
training. It does not establish the cause of failure. Narval SSH currently times
out, so the remote images could not be inspected and the new diagnostic replay
has **not run**. The original 0/10 results and checkpoint selection are unchanged.

## Confirmed from saved traces

Finger separation here is the sum of the two measured finger-joint positions.
“Near zero” means less than 1 mm; this is an analysis threshold, not a grasp label.
Each policy ran 3,000 ticks across ten episodes.

| Policy | Gripper commands below -1 / above +1 | Closing clips with separation already <1 mm | Post-step separation <1 mm | Episodes ending <1 mm |
| --- | ---: | ---: | ---: | ---: |
| Base | 0 / 0 | 0 / 0 | 2,284 / 3,000 (76.1%) | 10/10 |
| SFT 500 | 419 / 68 | 419 / 419 (100%) | 2,628 / 3,000 (87.6%) | 10/10 |
| SFT 1,000 | 2,098 / 97 | 2,035 / 2,098 (97.0%) | 2,321 / 3,000 (77.4%) | 9/10 |

The original base failed without any gripper clipping. Almost all excessive
closing commands from the trained policies occurred after the fingers were
already nearly closed. Applied commands stayed bounded. Thus clipping alone
does not explain the shared failure pattern; it may accompany the policy
remaining in an unsuccessful state. This is an association, not a causal test.

The frozen training distribution has a 1st percentile finger position of about
13.9 mm **per finger**. The corresponding rollout positions before actions fell
below that threshold on 81.1%, 88.2%, and 77.6% of ticks for base/500/1000.
Both fingers have the same below-quantile counts. Fully closed fingers therefore
lie well outside the central training range for these state channels. Training
demonstrations supply little coverage of such states; this supports investigating
missed grasps and recovery, without proving that either caused the failures.

One contrasting case is seed **200009** at update 1,000: separation remains about
30.7 mm from ticks 30–100 and ends at 29.1 mm. A nonzero gap could indicate an
object/contact constraint, but positions alone cannot identify what is held.
Most of the other rollouts spend long intervals at zero separation. Neither this
case nor a final closed gripper proves whether a peg was ever grasped or dropped.

Training gripper quantiles are exactly -1 and +1. Its saved mean and variance
give E[action²] = 0.999999999999988, consistent with essentially binary endpoint
commands under the validated [-1, 1] source bounds. Modest regression overshoot
around those endpoints is plausible. It is not evidence of reversed gripper
semantics or double normalization; the physical action checks passed previously.

## Missing evidence and prepared instrumentation

The old traces contain actions, robot joint states, and terminal/success flags.
They omit peg/contact geometry, grasp and alignment events, and intermediate
images. Initial/final camera snapshots exist on Narval but are unavailable locally.
These gaps prevent identifying a failed grasp, a later drop, alignment failure,
or insertion failure reliably from the current records.

The pinned RLinf wrapper already computes current grasp, five-consecutive-tick
grasp, prealignment, partial insertion, tool-to-peg distance, and peg-to-hole
geometry, including when RLT switching is off. The opt-in evaluator now records
those values and intermediate main/wrist snapshots. They do not enter policy
observations or rewards. Event first ticks and occupancy counts are reported
separately; geometric events are not assumed to form a linear sequence.

The prepared replay compares base/500/1000 on seeds **200000 and 200009**, selected
after inspection for contrasting finger behavior. This is exploratory diagnosis
of existing validation cases, not a fresh performance estimate, test-set result,
or new checkpoint selection. It contains no training. A post-run comparison
requires the original matching actions, robot states, rewards, ending flags,
and initial/final PNGs to match exactly. Any mismatch must be investigated before
attributing differences to task behavior. That GPU comparison remains pending.

## Reproduction and validation

The analysis command is:

```bash
PYTHONPATH=src .venv/bin/python -m vla_adapt.rollout_diagnostics \
  --root artifacts/sft-pilot-13070725 \
  --output artifacts/failure-analysis-20261224.json
```

Use a new output filename when rerunning. It checks trace continuity, controller
clamping, recorded counts, and initial/final states; its output includes hashes
of all three evaluation reports, 30 policy traces, and frozen normalization.
It reproduces the figures above without modifying the original artifacts.
Before edits, the original evaluations' source and manifest hashes matched the
local checkout at `cd9d3a7`. Original runtime files remain identifiable by those
recorded hashes; the new evaluator is a later version.

Cached native simulator and Stage-1 recipe sources were rechecked byte-for-byte
against GitHub revision `c663d6f32ecc251ce5c16ca7b09a86a5544bdbdf`. Native diagnostic
definitions are in `rlinf/envs/sim/maniskill/peg_insertion_side_variants.py`.
Local tests after the local follow-up: **31 passed, six runtime-dependent skips**
(37 total), including
analytical gripper counts, independent event timing, instrumented episode-loop
parity, selected-case dry-runs, input hashes, and replay mismatch detection.
The production recording helper is tested through early success at tick 25 and
a full 300-tick deadline. Completeness checks reject missing reached snapshots,
missing camera files, stale snapshot states, and inconsistent event summaries.
CSV exports now carry explicit purpose and policy columns. These are local checks,
not evidence that native camera capture or the GPU replay has run.
Slurm shell syntax passed. Native scalar conversion, snapshots, and replay parity
still need their Narval run. No new GPU or training results are claimed.

See [the diagnostic run guide](../docs/failure_diagnosis.md) and
[the task record](../TASKS/m1_failure_diagnosis.md). Claude independently reviewed
the local preparation and recorded findings: no blockers, ready to commit;
zero review fixes (`artifacts/failure-diagnosis-review.json`). The reviewer checked
native source semantics and recorded aggregate evidence, without rerunning tests
or inspecting remote images. Native execution and replay parity remain pending.
Claude also approved the local completeness/CSV follow-up with no blockers and
zero review fixes (`artifacts/failure-diagnosis-local-completion-review.json`).
Local preparation is complete; the next step remains the Narval diagnostic replay.
