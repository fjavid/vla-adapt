# Full-training-split SFT pilot on Narval

Narval A100 job `13070725` completed `0:0` on 2026-12-23 in **1,686 seconds
(28 minutes 6 seconds)**. All 29 runtime tests passed. The predeclared
[1,000-update pilot](../manifests/insertion_sft_pilot_plan.json) reduced its fixed
training-probe loss by about 53%, but base/500/1000 each achieved **0/10 insertions**
on the shared validation seeds. Clipping increased with training. Update 500 is
the provisional selection under the declared tie-break; no insertion-skilled
common backbone has been established.

## Training evidence

The run started from the original pinned π0.5 base with a fresh AdamW optimizer.
It performed exactly **1,000 optimizer updates**, batch size one, using only the
320 training episodes. Each episode supplied three complete ten-action windows;
40 supplied a fourth. The 1,000 draws contained 982 distinct starting windows
from 20,033 eligible complete windows. This balances episode visits and is not a
full pass over all training frames. No tail-padded targets were used.
The eligible count is 22,913 training frames minus 9 × 320 excluded tail starts.

| Training step | Fixed 16-window training-probe mean loss |
| ---: | ---: |
| 0 | 0.101222 |
| 500 | 0.052473 |
| 1,000 | 0.047622 |

These are in-sample flow-matching losses using the same examples, sampling noise,
time, and augmentations, not held-out task performance. All three probes restored
the training RNG state exactly and added 48 forward passes but no optimizer
updates. Average stochastic training loss was 0.080440 for the first 50 updates
and 0.037844 for the last 50. All losses, gradients, and updated parameters were
finite. Pre-clipping gradient norms ranged from 0.07938 to 4.02003; 111 updates
exceeded the declared norm-one clipping threshold.

All 190 intended action-expert tensors (430,098,464 parameters) changed.
All 477 frozen tensors (2,923,335,408 parameters) and the staged base checkpoint
remained unchanged. Training used fp32 parameter storage, native high matmul
precision, gradient checkpointing, native full 10x32 loss, and the unchanged
training-only normalization. Learning rates followed the declared 50-update
warmup and cosine decay. No RL updates or expert takeovers occurred.

Both fixed-budget resumable checkpoints are retained on Narval. Together they
occupy 10,323,063,926 bytes, below the 12 GiB cap. They require the original base
and the project loader. This uninterrupted pilot does not add a new GPU resume
comparison; exact fresh-process continuation was checked by the previous
[16-update run](sft_checkpoint_smoke.md).

Training took 626.64 seconds including preparation, model loading, probes,
checkpoint writes, and integrity checks. The optimizer-update calls took
342.24 seconds in total, with median 0.3377 seconds. Peak Torch allocated memory
during updates was 17.81 GiB. This excludes external simulator allocations.

## Validation and selection

Fresh processes evaluated validation seeds 200000–200009 for each policy.
Every policy episode reached the 300-tick deadline with zero reward/return.

| Policy | Successful insertions | Policy ticks | Clipped / executed components | Clipping rate |
| --- | ---: | ---: | ---: | ---: |
| Original base | 0/10 | 3,000 | 41 / 24,000 | 0.17% |
| SFT update 500 | 0/10 | 3,000 | 489 / 24,000 | 2.04% |
| SFT update 1,000 | 0/10 | 3,000 | 2,201 / 24,000 | 9.17% |

At update 500, 487 clipped components were gripper commands and two were joint 7.
At update 1,000, 2,195 were gripper commands, five joint 7, and one joint 4.
Maximum excess beyond [-1, 1] was 0.14358 and 0.11045 respectively in normalized
command units; the base maximum was 0.25382. Every applied command stayed within
[-1, 1]. Frequency and maximum excess describe different aspects of clipping.
These results justify inspecting failed rollouts and gripper behavior before
committing to a larger training budget; they do not identify the cause of failure.

Both trained checkpoints tied at zero successes. The predeclared rule therefore
chooses update **500**, independently of training loss or clipping. Update **1,000**
remains the final training checkpoint, and both files are retained. The
[selected-checkpoint pin](../manifests/insertion_sft_pilot_selected_checkpoint.json)
is explicitly provisional and does not promote it to the common research backbone.

Both trained policies loaded all 190 saved tensors with exact post-cast copies
and unchanged 477 frozen tensors. Paired base/SFT predictions on the first
observation differed by at most 0.97531 and 0.79946 respectively; actual rollout
proposals matched those paired SFT predictions exactly. The paired base actions
also matched the fresh baseline's first chunk exactly.

Package versions, source/base pins, reward/action/normalization hashes, seeds,
and resolved model/environment settings matched across policies, apart from
output paths. Retrieved traces passed continuity, initial/final robot-state,
clipping-count, and controller-bound checks. Local source hashes matched worker
records. Each evaluation passed deadline, collection-cutoff, and arranged-success
diagnostics; the arranged fixture is excluded from performance. Total interaction
was **9,018 control ticks**, including 18 diagnostic ticks. No test seeds or expert
takeovers were used. Local reconstruction reproduced the selection files exactly.

Evaluation workers took 320.18, 343.29, and 343.72 seconds for base/500/1000.
Each peaked at about 6.67 GiB of Torch allocated memory, excluding external
simulator allocations. Slurm host MaxRSS for the entire job was **48.06 GiB**,
within the 64 GiB allocation. All worker, interaction, storage, and job caps held.

## Provenance and limits

The training contract SHA256 is
`fd654368231e4be6539bcf2741a62c1f3e66bc4a802b56af6736f587dbee85d6`.
Checkpoint file hashes are:

| Step | SHA256 |
| ---: | --- |
| 500 | `008d2c051634c5c5efc931c9fc663750f694d777b1838627383eb010f99f9bef` |
| 1,000 | `2d26806b4fcc3ed353bc2f00e155465d7e5ded8e61b50f90b7fa29fd7458dd34` |

Full reports, ledgers, configurations, and text traces were retrieved locally
under `artifacts/sft-pilot-13070725/`; checkpoint binaries and camera snapshots
remain on Narval. Sibling `.log` and `-accounting.txt` files record tests and
Slurm accounting. `local_evidence_audit.json` records the local trace/contract
checks, with its analysis script at `artifacts/audit_sft_pilot.py`.
The training contract includes
the entire sample schedule, transformed-input hashes, package versions, code
hashes, normalization, optimizer settings, and original base/upstream pins.
The [run guide](../docs/sft_pilot.md) describes execution and selection semantics.

This is a provisional single-training-seed pilot. Source demonstrations lack
reset/layout IDs, so separation from online evaluation scenes remains unverified.
Reserved test seeds remain unused. Neither training loss reduction nor checkpoint
selection alone establishes an insertion-skilled common backbone or completes M1.

Claude approved the implementation preflight, operational amendments, and final
evidence review with no blockers: ready to commit; zero blocking review fixes.
The final verdict is recorded in `artifacts/sft-pilot-final-review.json`.
The reviewer checked source, reported metrics, and retrieved evidence, and supplied
the eligible-window derivation above. The review did not include direct inspection
of remote binaries/PNGs or a rerun of the experiment. Binary-copy and GPU RNG
checks are recorded runtime assertions, not direct reviewer observations.
