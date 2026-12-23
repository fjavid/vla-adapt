# Bounded SFT pilot

`manifests/insertion_sft_pilot_plan.json` declares this single-seed experiment
before its results: 1,000 updates from the original pinned base, batch size one,
checkpoints at 500/1000, and ten shared validation seeds for base/500/1000.
Run it on Narval with `sbatch scripts/narval/sft_pilot.sbatch`.

For a local plan without model packages or output creation:

```bash
PYTHONPATH=src .venv/bin/python -m vla_adapt.sft_pilot run \
  --output artifacts/pilot-preview --dry-run
```

The job requests one A100, four CPUs, 64 GiB RAM, and one hour. Training has a
1,200-second worker cap; each of three evaluations has a 480-second cap. Bounded
runtime/base staging adds at most 420 seconds and two trained-weight copies at
most 180 seconds. Two checkpoints must occupy less than 12 GiB; simulations are
capped at 9,030 ticks including diagnostics. Large files stay in `artifacts/`.
No new dependencies, upstream modifications, or test episodes are involved.
The dataset package overlay is active for tests/training only; the evaluation
processes use the original inference runtime without that overlay.

## Training data and optimizer

The runner uses all 320 frozen training episodes. It shuffles episode order each
cycle with a private seeded Python RNG, then samples one complete ten-action
window uniformly within each visited episode. Each episode gets three visits;
40 episodes get a fourth. All original global frame indices are preserved.
Episode-tail starting positions without ten real targets are excluded; the
remaining complete windows are the sampling pool. This balances episodes, rather
than sampling uniformly over all frame starts. It is not a full pass over every
training frame. Every sampled raw index/window is checked before transformation.

The fixed 1,000 transformed CPU batches occupy about 1.8 GiB and are prepared
before restoring training RNGs. Inputs and the complete sample schedule are
fingerprinted in the checkpoint contract. State/actions are explicitly float32;
images remain native BCHW. Normalization is the unchanged training-only manifest.

Training retains native full 10x32 flow-matching loss, image augmentations,
fp32 parameter storage with native high matmul precision, gradient checkpointing,
and frozen vision/language parameters. RLT stays off. AdamW warms up linearly
over updates 1–50 to 2.5e-5, then follows cosine decay to 2.5e-6 at update 1,000.
Betas are (0.9, 0.95), epsilon is 1e-8, weight decay is 1e-10, and clipping is at
gradient norm 1. The next 1-based update counter determines the learning rate.

The first 16 scheduled training windows form an in-sample loss probe. At base,
500, and 1,000, it uses identical noise/time/augmentations with no optimizer step.
Python/NumPy/Torch CPU/CUDA RNG states are restored and checked afterward. This
probe measures optimization on training examples, not held-out task competence.
Its 48 extra forwards are separate from the 1,000 optimizer updates.

Checkpoints contain action-expert parameters, AdamW state, counters, RNGs, and
the full run contract, and require the original base. Each checkpoint also gets
a `.manifest.json` pin for evaluation. The training runner accepts `--resume`
from its update-500 checkpoint with a new output directory. It verifies the same
contract and resumes the fixed data cursor and update-indexed learning rate.
The one-command pilot and its summary expect a fresh uninterrupted 1,000-update
run. The previous 16-update run established native fresh-process continuation;
this pilot does not add another GPU resume comparison.

## Evaluation and selection

After training, fresh processes evaluate the base and both saved checkpoints
using validation seeds 200000–200009, 300-tick deadlines, unchanged reward and
action contracts, and no expert takeover. The existing diagnostic fixtures and
checkpoint-copy/paired-prediction checks remain enabled. The evaluator accepts
`--validation-episodes 10` and `--sft-manifest PATH` for a generated checkpoint pin;
its defaults still reproduce the two-episode, update-16 check.

The summary requires matching base weights, runtime packages, seed/deadline
settings, and reward/action/normalization manifests. It chooses the trained
checkpoint with more validation successes, with ties going to the earlier step.
The base is reported separately; it is not a trained-checkpoint candidate.
Both fixed-budget checkpoints remain available. The final training checkpoint
and the selected checkpoint are recorded separately. Selection is provisional;
it does not establish an insertion-skilled common backbone or final test result.

Outputs under `artifacts/sft-pilot-JOB/` include training contracts, per-update
losses/gradients/learning rates/timing, fixed probes and parameter ledgers;
three evaluation reports with traces/images; `comparison.json`; and
`selected_checkpoint.json`. Loss reduction and validation success must be
reported separately. Monitor action clipping alongside success before scaling.

## Recorded pilot

Job `13070725` completed all 1,000 updates and evaluations. Base/500/1000 each
scored 0/10, so the declared tie-break selected update 500. Clipping increased
with training. See [the results](../reports/sft_pilot.md) before scaling this recipe.

The tracked `manifests/insertion_sft_pilot_selected_checkpoint.json` is a copy of
the generated provisional pin. To evaluate that checkpoint explicitly, supply
`--sft-checkpoint artifacts/sft-pilot-13070725/training/step-500.pt` and
`--sft-manifest manifests/insertion_sft_pilot_selected_checkpoint.json` to the
evaluator. This does not change its existing update-16 default manifest.
