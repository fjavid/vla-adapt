# M1 status: bounded checks passed; foundation incomplete

Updated 2026-12-23. Pinned demonstrations, physical action/transform checks, and
native loader partition/window checks passed on Narval. Fixed evaluation and one
action-expert SFT update also passed. A 16-update SFT run and exact fresh-process
checkpoint continuation passed in job `13000734`. Saved-policy evaluation passed
in job `13068863`, with zero success in two validation episodes. This completes the
validation scope in `TASKS/m1_demonstration_validation.md` and the runtime checks
in `TASKS/m1_action_and_loader_validation.md`, not the full M1 milestone or T03
episode storage contract. A full-training-split 1,000-update pilot now completed
in job `13070725`; base/500/1000 each scored 0/10 on shared validation seeds.
The latest work is in `TASKS/m1_sft_pilot.md`. A competent common checkpoint
remains unestablished.

## Observed results

CPU Slurm job `12906906` completed with exit `0:0` in **3 minutes 21 seconds**.
Validation itself took 195.59 seconds. The allocation was four CPUs, 16 GiB, and
a 20-minute cap; Slurm batch MaxRSS was 10,014,132 KiB (about 9.55 GiB).

- All **407 files / 9,823,582,255 bytes** matched their pinned source hashes.
- All **400 episodes / 28,681 frames** passed dimensions, finiteness, indices,
  timestamp, and normalized controller-bound checks. Episode lengths were 49–100.
- All **57,362 embedded camera images** decoded as 384×384 RGB.
- No identical complete episodes were found using state, action, and decoded
  camera content. This does not exclude partial overlap or similar scenes.
- Actions stayed within `[-1, 1]`; seven arm channels and one gripper channel
  were stored per tick. No source actions were modified during validation.

| Partition | Episodes | Frames |
|---|---:|---:|
| Training | 320 | 22,913 |
| Validation | 40 | 2,798 |
| Test | 40 | 2,970 |

The partitions are disjoint whole episodes, selected with the fixed seed-0 hash
ordering before any action windows. The new normalization uses only the 22,913
training frames, each tick once. It contains mean, population standard deviation,
and exact linear 1st/99th percentiles, computed in float64. It is separate from
the dataset-wide reference normalization used in the M0 compatibility run.

## Frozen inputs and outputs

Dataset: `RLinf/rlt-maniskill-PegInsertionSide-v1-400-succ`, revision
`2b92d5ef3fe274d30219130133f9e34c7ab91ebf`. Source and task compatibility limits
are documented in [demonstrations.md](../docs/demonstrations.md).

| Tracked manifest | SHA-256 |
|---|---|
| `manifests/insertion_demonstrations_source.json` | `6b9fe2aa90acd9a3481a68f9655c94cbf586d4ace0e6c4a97c7ada303e69038d` |
| `manifests/insertion_demonstrations_split.json` | `e3cf282552590fc77563e177f9be8a0b2ac127a5dc62968175adcaf9f2c769e2` |
| `manifests/insertion_train_norm_stats.json` | `b94d0120b6f19778611a4c733280390319d87078c77437cf535e097c48d7215c` |

On Narval, the dataset is under `artifacts/datasets/insertion-400`. The complete
report, episode fingerprints, partitions, and statistics are in
`artifacts/data-validation-12906906/`. The sibling `.log` and `-accounting.txt`
files record tests, progress, and Slurm accounting. Copies of these small
artifacts were retrieved locally, with the split/statistics hashes verified.

The runtime was Python 3.11.5, NumPy 1.26.4, Polars 2.2.0, and Pillow 13.0.0,
already pinned in `requirements/narval-pi05-inference.txt`. All 13 tests passed
on Narval. Locally, 10 passed and the three data-runtime tests skipped because
their packages are absent. Python/shell syntax and CLI help checks passed.

## Action and loader checks

The source lacks reset seeds and scene/dynamics IDs, so these partitions do not
prove layout separation. It also lacks rewards, terminal flags, and the final
next observation; successful insertion and physical replay remain unverified.

The action-interface checks now pass: Narval A100 job `12992534` completed with
exit `0:0` in 90 seconds, using 53 simulated control ticks. All seven positive
joint commands produced the expected 0.025 rad target delta and positive motion.
The gripper closed to zero measured width and opened to 0.079996 m. Native
float32 normalization round-trip errors were below 6e-8. Ten-tick execution and
early truncation after three ticks matched native chunk execution with zero
error in states, targets, commands, rewards, and terminal flags. All 15 tests
passed; Slurm batch MaxRSS was 5,721,468 KiB. The worker took 50.35 seconds.

See [action_contract.md](../docs/action_contract.md) for the interface and run
instructions. Evidence, including the 53-tick trace, is under
`artifacts/action-validation-12992534/`. The initial probe retained stale
controllers after reset (`12988748`); corrected references and regression tests
resolved that failure. A direct environment-copy attempt (`12990368`) timed out
before the worker ran. A CPU-prepared runtime archive allowed node-local loading;
the established inference environment and model weights remain unchanged.

CPU job `12993229` passed all 1,200 native action-window checks across all 400
episodes and one two-example transformed batch per partition. The 320/40/40
episode splits remain unchanged. Original global frame indices are selected
before lazy native windows, avoiding LeRobot 0.3.3's nonconsecutive-episode index
problem. Every checked window matched source actions exactly, including repeated
last actions at episode ends. Native normalization matched the explicit frozen
training statistics exactly. The job completed `0:0` in 91 seconds (66.96 worker
seconds), with MaxRSS 12,872,152 KiB. All 16 tests passed; locally 13 passed and
three data-runtime tests skipped.

See [native_loader.md](../docs/native_loader.md) for dependencies, layout and
padding semantics. Reports and per-window records are under
`artifacts/loader-validation-12993229/`, with sibling logs/accounting. Job
`12993206` was canceled during source hashing to correct a BCHW/BHWC assertion.
The inference environment, original data, split, and statistics remain unchanged.

## Remaining gates

Native OpenPI repacking drops `actions_is_pad`, so repeated tail targets have no
padding-loss mask in this route. Actions and state emerge as float64, while images
are float32 BCHW. The one-update probe explicitly casts state/actions to float32
and passed native forward/backward layout handling on a complete window.

The [fixed evaluator](evaluation_probe.md) passed success/deadline/cutoff diagnostics
and two full nominal validation episodes. Both policy episodes ended at the
300-tick deadline with no success. The test seeds remain untouched. The
[learner probe](learner_probe.md) passed one native action-expert SFT update on
one training example, with all backbone parameters unchanged and 17.41 GiB peak
allocated GPU memory. This does not establish full-model fine-tuning feasibility,
an insertion-skilled reference checkpoint, or a full training pipeline.

The [SFT checkpoint smoke](sft_checkpoint_smoke.md) saved checkpoints at updates
8 and 16, then exactly reproduced updates 9–16 in a fresh process. It preserved
all frozen parameters and the source checkpoint. This validates bounded native
SFT persistence, not insertion competence or RL resume.

The [saved-policy evaluation](sft_evaluation.md) verified loading all 190 updated
action-expert tensors into native mixed-precision inference, preserving all 477
frozen tensors. Paired predictions changed and matched the actual first rollout
proposal. Both validation episodes timed out with zero success, matching the base
result. Executed-component clipping increased from 1/4800 to 451/4800, mostly
gripper commands. All controller inputs stayed within bounds. Test seeds remain unused.

The [full-training-split pilot](sft_pilot.md) completed 1,000 updates over all
320 training episodes, with fixed probes and saved checkpoints at 500/1000.
Training-probe loss fell from 0.1012 to 0.0476. Base/500/1000 each scored 0/10 on
ten shared validation seeds; clipping increased from 0.17% to 2.04% and 9.17%.
The declared success/earlier-step rule selects update 500 provisionally, while
update 1000 remains the final checkpoint. This is not a promotion to the common
research backbone. Inspect failed rollouts and gripper behavior before scaling.

Remaining work includes establishing a competent common task checkpoint,
full transition storage/replay and actual RL target
tests, and broader reproducibility checks. M1 stays partial. The progress record is
[M1_checklist.json](M1_checklist.json).

Claude independently reviewed demonstration validation: no blockers, ready to
commit, with zero review-driven fixes. Claude also reviewed the corrected action
probe and final runtime evidence: no blockers, ready to commit. Those action-probe
rewards were zero; the later arranged evaluator fixture verified a nonzero reward.
Claude independently reviewed the loader implementation and final evidence:
no blockers, ready to commit; zero review-driven fixes.
Claude reviewed the fixed evaluator and final evidence with no blockers.
Claude independently reviewed the one-update learner probe and evidence:
no blockers, ready to commit; zero review-driven fixes.
Claude independently reviewed the 16-update SFT/checkpoint run and final evidence:
no blockers, ready to commit; zero review-driven fixes.
Claude independently reviewed saved-policy evaluation and its final evidence:
no blockers, ready to commit; zero review-driven fixes.
Claude independently reviewed the full-training-split pilot and final evidence:
no blockers, ready to commit; zero blocking review fixes.
