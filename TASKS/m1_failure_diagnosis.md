# Task: Inspect SFT failures and prepare instrumented replays

Source: task preparation, evaluation logging, and common-checkpoint gates in
`SPECS/vla_rl_research_implementation_plan.md`. Style: mvp.
Codex implements; Claude independently reviews. The user authorized resuming
the work and necessary scripts/tests plus reviewed commits/pushes.

## Findings and scope

Pilot `13070725` gave zero insertions for base/500/1000. Inspect its saved traces
without changing them. Distinguish controller clipping from actual gripper width,
compare observed states with frozen training quantiles, and preserve uncertainty:
finger separation does not establish a grasp or identify the failed task stage.
Native RLinf exposes grasp/alignment/partial-insertion measurements that our
previous records omitted. Add opt-in observation of those fields and intermediate
camera snapshots, preserving actions, seeds, reward, normalization, and termination.

## Batch 1: Analysis and diagnostic replay preparation

Status: local preparation approved; Narval execution pending

Provide reproducible offline gripper analysis and a `--failure-diagnosis` evaluator
mode. It reuses validation seeds 200000 and 200009 under base/500/1000, with the
same per-episode policy RNG and 300-tick deadline. These cases were chosen after
observing near-zero versus sustained nonzero finger separation. Label outputs as
exploratory inspection of existing validation failures, not new performance
evidence or checkpoint selection. Reserved test seeds remain unused.

Use the native current-grasp, five-tick sustained-grasp, alignment, and partial
insertion flags plus geometric distances. Record first event ticks, occupancy
counts, final values, and minimum distances separately; they are not an assumed
linear sequence of stages. Add main/wrist snapshots at ticks 10/20/30/40/50/100/
200/300, only if reached. Measurements stay outside policy inputs and rewards.

The prepared Narval job uses one A100, four CPUs, 64 GiB RAM and 30 minutes.
Runtime/base staging caps: 180 seconds each; two SFT copies: 90 seconds each;
tests: 120 seconds; three evaluators: 300 seconds each; replay comparison:
30 seconds. Total command caps are 1,590 seconds. At most 1,830 control ticks and 156 PNGs including the existing
diagnostic fixtures and initial/final views. No optimizer updates, new datasets,
new dependencies, or checkpoint changes. Outputs use a new ignored directory.

Validate with synthetic analytical traces, an instrumented episode loop and
dry-run checks. Independently review implementation, analysis, and honest runtime
limits before commit/push. Original reports and scientific contracts stay intact.

## Batch 2: Complete local artifact checks

Status: complete; native execution remains pending

The user asked to finish useful local work while Narval is unavailable. Require
all scheduled, reached intermediate snapshots and both camera files before the
replay can pass. Check snapshot state against the corresponding post-step state
and event summaries against the per-tick native metrics. Exercise the actual
observation-recording helper locally, including an early terminal event and a
full deadline. Label CSV rows with the run purpose and policy so selected-case
diagnosis remains identifiable outside its directory. No new GPU requests,
training changes, simulator contracts, or expanded experiment scope.

Acceptance: local analytical/integration tests pass; independent review approves
the small change; code/docs are committed and pushed. Native execution remains
the outstanding gate below. After local preparation is complete, wait for Narval.

## Execution gate

On 2026-12-24 Narval SSH timed out; the previous session recorded the announced
login-node shutdown. Local implementation can be completed and reviewed now.
GPU execution, intermediate images, and native metric verification remain pending
until the cluster is reachable. Do not claim the prepared instrumentation ran.
On resumption: pull the reviewed commit, submit `scripts/narval/diagnose_sft.sbatch`,
retrieve the outputs, verify replay parity against the original matching cases,
inspect the images/metrics, and review conclusions before changing training.

## Acceptance

- [x] Existing-trace analysis is reproducible and distinguishes evidence from inference.
- [x] Optional telemetry and snapshots preserve the existing evaluator defaults in local checks.
- [x] Selected-case labeling and runtime/interaction bounds are explicit and tested locally.
- [x] Local tests and independent review pass; preparation is committed and pushed.
- [ ] Narval replay, original-action parity, images, and native task metrics verified.

## Review history

Codex implemented the scoped preparation. The full local suite ran 35 tests:
29 passed and six require the Narval runtime. Offline analysis reproduced the
saved-trace statistics; dry-run and Slurm shell syntax checks passed. The replay
comparison has a synthetic happy path and a changed-action rejection test.
Claude independently approved the preparation with no blockers: ready to commit.
The verdict is `artifacts/failure-diagnosis-review.json`; zero review fixes.
No GPU execution is claimed. Nonblocking notes: investigate reset/reconfiguration
if seed-200009 parity differs; native intermediate-snapshot coverage still needs
the GPU run; the existing CSV needs its accompanying labeled `validation.json`.

For the local follow-up, Codex added checks for required snapshot coverage,
camera-file presence, post-step state matching, and aggregate/trace consistency.
The production recording helper now runs in local early-success/deadline tests;
CSV output includes purpose/policy labels. All 37 local tests completed with
31 passes and six runtime-dependent skips. Claude independently approved the
follow-up with no blockers (`artifacts/failure-diagnosis-local-completion-review.json`);
zero review fixes. The reviewer inspected code and tests without rerunning them.
One nonblocking note remains: full replay fixture tests stop before the first
snapshot, while reached-snapshot validation is covered directly and through the
production observer/episode-loop tests. The GPU gate remains unchecked.
Local preparation is complete. Wait for Narval before the diagnostic replay.
