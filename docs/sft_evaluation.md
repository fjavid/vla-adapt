# Evaluate the saved action-expert checkpoint

Run `sbatch scripts/narval/evaluate_sft.sbatch` on Narval. It evaluates the pinned
reference update-16 checkpoint from SFT job `13000734`, chosen by its fixed
training budget rather than validation results. The allocation is one A100,
four CPUs, 64 GiB host RAM, and 20 minutes, with a 660-second worker cap and
separate bounded staging commands. Runtime, base weights, and the SFT checkpoint
are copied to node-local storage. No new packages are installed.

Local planning does not load model packages or create an output directory:

```bash
PYTHONPATH=src .venv/bin/python -m vla_adapt.evaluation \
  --rlinf external/RLinf --checkpoint artifacts/checkpoints/pi05_base_openpi \
  --sft-checkpoint artifacts/sft-smoke-13000734/reference/step-16.pt \
  --output artifacts/evaluation-sft-preview --dry-run
```

Without `--sft-checkpoint`, the evaluator still runs the original base policy.
`--validation-episodes` selects a prefix of the frozen validation seeds (default
two); `--sft-manifest` can supply a generated pilot checkpoint pin. Its default is
the tracked update-16 pin. These options support the [SFT pilot](sft_pilot.md).
With it, `policy_checkpoint.py` verifies the file against
the selected manifest, then checks the saved training
contract, parameter-state digest, base hash, pinned upstream revision, and all
source/split/normalization/action manifest hashes. The evaluation configuration
must match training after the explicit changes to evaluation mode, per-episode
RNG, and bf16 inference. The staged normalization must match the training hash.

The loader copies exactly the action-expert parameter set into native `Pi0Eval`.
Each saved fp32 tensor is cast to the destination parameter dtype, preserving
native mixed precision: selected Gemma/SigLIP tensors use bf16 and the native
fp32 exceptions remain fp32. Every copy must match exactly after casting. A full
parameter ledger checks that frozen vision/language parameters are unchanged and
only the intended parameters change. All parameters stay frozen during rollout.
Training optimizer and RNG state are not restored.

Before the first rollout, the worker predicts actions on the initial validation
observation using the original base, loads the SFT parameters, and predicts again
with identical sampling noise. Both outputs must be finite and different. These
two calls cause no environment steps. The actual rollout starts with a fresh
generator at the same policy seed, and its first proposal must exactly match the
adapted prediction. This demonstrates that the loaded weights are used by the
real environment-facing policy path; it does not demonstrate insertion skill.

The evaluator preserves the original three diagnostics and validation seeds
200000/200001. Policy seeds are 1200000/1200001, the task deadline is 300 ticks,
and the total interaction cap is 610 ticks. Reward, success predicate, action
bounds, normalization, inference precision, chunk length, and takeover settings
match the previous base evaluation. No test seeds, training, or checkpoint
selection are involved. The comparison is against historical job `12995555`;
two episodes are not a reliable success-rate estimate or a causal study.

Artifacts under `artifacts/evaluation-sft-JOB/` include `validation.json`, the
loading/paired-prediction evidence, `sft_parameter_checks.json`, `episodes.csv`,
per-tick actions/states/rewards, and initial/final camera snapshots. Clipping is
counted over executed action components only, excluding unexecuted chunk tails.
In `validation.json`, `weights_sha256` identifies the original base;
`sft_loading.checkpoint_sha256` identifies the loaded SFT checkpoint. Large
weights and simulator artifacts stay out of Git.
