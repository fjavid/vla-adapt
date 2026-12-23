# SFT checkpoint continuation passed on Narval

On 2026-12-22, job `13000734` completed `0:0` in **348 seconds** on one A100.
All 21 tests passed, including a CPU AdamW continuation test that also rejects a
changed resume contract. Local tests passed with four runtime-dependent skips;
the local dry-run and Slurm shell syntax check passed.

The reference worker performed 16 native SFT updates on 16 complete windows from
16 training episodes, with the frozen training normalization. Its saved policy
contains 16 updates. A fresh process loaded the original base plus the update-8
checkpoint and repeated updates 9–16. The experiment therefore used **24 physical
policy optimizer calls**, with no simulator interactions or held-out examples
used for updates or selection.

The continuation matched **exactly**: all eight losses and gradient norms, every
final parameter fingerprint, AdamW moments/counters, and Python/NumPy/Torch
CPU/CUDA RNG state. Both processes changed all 190 intended trainable tensors
(430,098,464 parameters), preserved all 477 frozen vision/language tensors
(2,923,335,408 parameters), and verified that the node-local base copy stayed
unchanged and matched the locked hash. The original base on Lustre was only read
for staging; it was not separately hashed after the run. Serialized checkpoint
files have different byte hashes; their logical
parameter, optimizer, and RNG hashes are identical.

| Measurement | Observed |
| --- | ---: |
| Reference worker, including verification/loading/saving | 204.63 s |
| Fresh resume worker, including verification/loading/saving | 104.63 s |
| Measured update work, reference / resumed | 6.08 s / 2.94 s |
| Peak measured allocated GPU memory | 17.81 GiB |
| Slurm maximum host RSS | 49.32 GiB |
| Three saved checkpoints combined | 14.42 GiB |
| Reference training loss range | 0.02565–0.12650 |

Losses use different windows and fresh flow-matching noise/time/augmentations;
their trend is not evidence of improved insertion success. Precision is fp32
parameter storage with native `high` matmul precision, which permits TF32.
The exact continuation result applies to this fixed runtime/GPU, not arbitrary
hardware or software changes. This is a persistence check, not a full training
recipe, selected common backbone, or RL resume test. A subsequent
[simulator evaluation](sft_evaluation.md) on 2026-12-23 returned zero success in
two validation episodes. M1 remains partial.

## Artifacts and provenance

On Narval, the retained final checkpoint is
`artifacts/sft-smoke-13000734/reference/step-16.pt` (5,161,434,107 bytes).
It requires the original pinned base checkpoint and the project checkpoint
loader; it is not a standalone RLinf Stage-1 actor directory. A subsequent
[evaluation loader](../docs/sft_evaluation.md) supports this checkpoint together
with the original base. The halfway checkpoint and resumed final checkpoint are
also retained. Large weights stay on Narval and out of Git.

- Base weights SHA256: `f6391204c480d6c54d31d63601e7963ef23301157df052a4b8183e7b019ce2f1`.
- Run contract SHA256: `f4d8363c69a8c8a80547c5949aefba864cb4419a3f0bd5079e5ec8ae8bc2d193`.
- Reference update-16 file SHA256: `3ae0bd90abe1b7068290c49f64dd493c4fc73850324dc5a48e8be4f623986419`.
- Final action-expert state SHA256: `9896e257838991ed9faf76953428aff734cd5dd02fe4be6fec38964e3a47795e`.
- Both workers' contracts, per-update reports, parameter ledgers, checkpoint
  sidecars, normalization copies, and comparison are under
  `artifacts/sft-smoke-13000734/`, copied locally for review.
- Slurm log/accounting: `artifacts/sft-smoke-13000734.log` and
  `artifacts/sft-smoke-13000734-accounting.txt`.

Claude independently reviewed the implementation and recorded runtime evidence:
no blockers, ready to commit; zero review-driven fixes. The reviewer did not
inspect the large checkpoint binaries or rerun tests; the fresh-process loading
and equality checks were executed by the Narval job.

Reproduction commands and checkpoint semantics are in
[the run guide](../docs/sft_checkpoint_smoke.md).
