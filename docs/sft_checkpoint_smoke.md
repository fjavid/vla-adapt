# Small SFT run and restart check

Run on Narval with `sbatch scripts/narval/sft_smoke.sbatch`. The allocation is one
A100, four CPUs, 64 GiB host RAM, and 25 minutes. Runtime archives and base weights
are staged on node-local storage; each training process has a 500-second cap.
No additional dependencies or modifications to pinned RLinf are needed.

For a local plan, without loading model packages or creating outputs:

```bash
PYTHONPATH=src .venv/bin/python -m vla_adapt.sft_smoke run \
  --output artifacts/sft-preview --dry-run
```

The runner takes one complete ten-action window from each of the first 16 training
episodes in the frozen split. Each window starts at `floor((episode_length-10)/2)`.
Original global frame indices are preserved. Native transforms use the frozen
training normalization. State/actions are explicitly cast to float32; images are
float32 BCHW. No repeat-tail targets occur. Source-file integrity checks cover the
full dataset, but only these training windows reach the learner.

Training uses batch size one and native full 10x32 flow-matching MSE with training
image augmentations. The action expert and action/time projections are trainable;
vision/language parameters are frozen explicitly. Parameters use fp32 storage and
native `high` matmul precision (TF32 is allowed), with gradient checkpointing.
AdamW uses learning rate 2.5e-5, betas (0.9, 0.95), epsilon 1e-8, weight decay
1e-10, and gradient clipping at 1. There is no scheduler, warmup, or RLT module.
These are smoke settings, not a full task-preparation recipe.

The first process performs 16 updates, saving after updates 8 and 16. The second
process starts from the original base and restores update 8, then repeats updates
9–16. The data cursor is the completed-update counter into the fixed 16-window
sequence. All transformed batches are prepared before restoring RNGs. A run
contract binds weights, manifests, project/upstream code, samples, transformed
batch hashes, optimizer settings, model configuration, packages, and numerical
settings. Resume rejects a changed contract or checkpoint-file digest.

Each `.pt` file contains action-expert parameters, AdamW moments and step counters,
the completed-update counter, and Python/NumPy/Torch CPU/CUDA RNG states. Its JSON
sidecar records file size, file digest, contract digest, and logical state digests.
The original base checkpoint is required to reconstruct the frozen parameters.
This format is consumed by `vla_adapt.training_checkpoint.load_checkpoint` for
resume, and by the [saved-policy evaluator](sft_evaluation.md) for bounded
inference using the original base. It is not a standalone RLinf Stage-1 actor. New output
directories and checkpoint filenames are required. Three checkpoints together
must stay below 20 GiB.

The fresh-process check requires exact agreement of continuation losses, gradient
norms, all parameter fingerprints, optimizer state, RNG state, and counters on
the same GPU/runtime. It does not promise bitwise portability between different
hardware or library versions. Both workers check finite gradients/weights, frozen
parameter invariance, and an unchanged node-local base copy matching the locked
hash. The original base is only read when staging. Total physical optimizer
calls are 24; the retained final policy has undergone 16 updates. No simulation,
held-out evaluation, checkpoint selection, or task-skill claim follows from this
test. No critic, target network, replay buffer, or RL resume path is involved.

Outputs are under `artifacts/sft-smoke-JOB/`: `reference/`, `resumed/`, and
`comparison.json`. Each worker saves the plan, contract, model configuration,
per-update losses/timing/memory, parameter ledger, and checkpoint sidecars. The
large checkpoint files remain on Narval and stay out of Git.
