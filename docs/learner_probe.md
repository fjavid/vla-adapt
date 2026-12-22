# One native SFT update

This probe checks whether an actual supervised learner update works with the
validated π0.5 checkpoint and loader. It is not common task preparation, a
training recipe, an RL update, or evidence of insertion competence.

It uses the first complete ten-action window in the frozen training partition.
Source files are rehashed, and every normalization field must match the frozen
training-only statistics. The native LeRobot/OpenPI loader supplies the batch.
State/actions are explicitly cast from float64 to float32; images stay float32
BCHW. RLinf's native SFT preprocessing handles its internal image layout.

## Parameter and loss scope

The native `Pi0` SFT model loads the official base checkpoint in fp32, with RLT
disabled. After `train()`, native `freeze_vlm()` freezes vision, text embeddings,
and Gemma expert 0. Gemma expert 1 and action/time projections remain trainable.
The probe checks every parameter name against this intended scope and verifies
that the optimizer owns exactly those trainable tensors. Non-reentrant gradient
checkpointing is enabled.

One forward call uses native `model(data=(observation, actions))`, including
native training augmentation, sampled flow noise/time, and mean flow-matching
loss across all 10×32 coordinates. Padded model dimensions retain native loss
semantics. The chosen window has no episode-end padding; this does not implement
a padding-masked loss for other windows.

One backward pass must yield finite gradients on every trainable tensor and a
nonzero gradient somewhere. Frozen tensors must have no gradients. Gradient norm
is clipped to 1 before exactly one AdamW update. Settings follow the upstream
optimizer values: learning rate 2.5e-5, betas (0.9, 0.95), epsilon 1e-8, weight
decay 1e-10. There is no warmup or scheduler for this one-step diagnostic; foreach
is disabled. These settings do not reproduce the full upstream distributed run.

SHA-256 fingerprints of every parameter before/after must show changes confined
to the action expert, with all frozen tensors unchanged. A second forward with
the same reset RNG seed records post-update loss; it performs no backward/update.
The checkpoint file digest is checked again and must remain unchanged. Updated
weights and optimizer state are discarded when the worker exits.

## Run and evidence

Prepare the runtime archive and dataset package overlay using
[native_loader.md](native_loader.md), then run:

```bash
sbatch scripts/narval/learner_probe.sbatch
```

The job requests one A100, four CPUs, 64 GiB CPU RAM, and 25 minutes. Runtime,
overlay, and checkpoint staging have 180/60/180-second caps; the worker has a
1,000-second timeout after tests. No additional dependencies are installed.

The report records sample IDs, package and source hashes, parameter counts,
input/model precision, gradient norm, changed tensors, and loss values. Separate
timings and PyTorch memory peaks cover load, forward, backward, optimizer, and
post-update forward. Full parameter fingerprints are stored separately. Cold
one-step timings are not steady-state throughput estimates.

Narval job `12995724` completed `0:0` in 167 seconds; all 19 tests passed.
It updated 430,098,464 parameters in 190 tensors and preserved all 2,923,335,408
frozen parameters. Loss on the same example/RNG fell from 0.174536 to 0.089459.
Peak allocated GPU memory across measured phases was 18,690,237,440 bytes
(17.41 GiB). See [learner_probe.md](../reports/learner_probe.md) for the profiles.

FP32 here describes tensor storage. Native `Pi0.__init__` sets float32 matmul
precision to `high`, permitting TF32 on the A100; this is not a strict IEEE-fp32
matmul benchmark. That setting follows pinned upstream code.

Full-model fine-tuning memory, FSDP/distributed
workers, checkpoint resume, RL targets, and task success remain unverified.
