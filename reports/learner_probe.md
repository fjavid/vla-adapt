# One-update SFT profile

Narval A100 job `12995724` completed `0:0` in 167 seconds on 2026-12-22, with
all 19 tests passing. The worker took 139.89 seconds including source validation,
native data loading, model loading, parameter hashing, and the measured phases.
Slurm CPU MaxRSS was 39,432,416 KiB. Locally, 16 tests passed and three data-runtime
tests skipped because their packages are absent.

The native π0.5 flow-matching loss ran on training episode 0, frame 0, using one
complete ten-action window. No validation/test example was used for the update.
State/actions were cast to float32; native SFT handled BCHW images correctly.

Exactly one AdamW update changed **all 190 intended trainable tensors**, containing
430,098,464 parameters. All 477 frozen tensors (2,923,335,408 parameters) retained
identical SHA-256 fingerprints. Every trainable gradient was finite, the gradient
norm before clipping was 1.595264, and frozen parameters had no gradients. The
original checkpoint digest was unchanged. Updated weights were discarded.

Loss on the same example with the RNG reset to the same seed changed from
**0.174536 to 0.089459**. This is a numerical training-path check; it does not show
generalization, improved control, or insertion competence.

| Phase | Seconds | Peak allocated GiB | Peak reserved GiB |
|---|---:|---:|---:|
| Model load | 27.255 | 12.52 | 12.62 |
| Forward/loss | 0.525 | 12.95 | 13.20 |
| Backward | 0.196 | 14.56 | 14.90 |
| Optimizer step | 0.071 | 17.41 | 17.88 |
| Post-update forward | 0.096 | 16.05 | 17.89 |

Peaks are PyTorch counters reset before each measured phase. Phase times include
CUDA synchronization; hashing, data loading, and job staging are outside this
table. These are cold one-step measurements, not steady-state throughput. FP32
describes tensor storage: pinned native Pi0 enables `high` float32 matmul
precision, allowing TF32. Full-model updates, distributed training, and checkpoint
resume were not tested.

Full results, resolved model settings, and parameter fingerprints are under
`artifacts/learner-probe-12995724/`, with sibling log/accounting files. Copies were
retrieved locally; the source hash and all frozen fingerprints were rechecked.
See [learner_probe.md](../docs/learner_probe.md) for exact settings and commands.
Claude independently reviewed the implementation and runtime evidence: no
blockers, ready to commit; zero review-driven fixes.
