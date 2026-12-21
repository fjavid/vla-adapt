# M0: local preparation

Status: deployed to Narval; login checks and GPU inventory passed. The actual
simulator/model rollout remains pending.

Implemented: dependency-free inventory, upstream Git verification, a bounded
simulator/model smoke worker, offline asset checks, and a Slurm job template.

The worker uses the audited RLinf environment and model interfaces. It records
actual task resolution, checkpoint hashes, normalization, package versions,
camera images, and per-tick actions. It does not implement training.

Local validation commands:

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
bash -n scripts/narval/smoke.sbatch
```

Batch 1: three tests passed and Claude review reported no blockers.
Batch 2: all nine local tests passed; shell and Python syntax checks passed.
The actual pinned upstream YAML recipes resolved through `build_configs` for
simulator-only, base, and Stage-1 modes using OmegaConf 2.3.0 in a temporary
directory. This required no torch/ManiSkill installation. Claude's initial
Batch 2 review found no blockers. A subsequent SAPIEN source check identified
that `PHYSX_DIR` does not relocate its native cache; the preflight and handoff
were corrected and a targeted cache-link test added. Claude's re-review found
no blockers. Batch 1 needed zero fixes; Batch 2 had one correction. The remaining
non-blocking setup note is to inspect any existing native PhysX cache before
linking the shared assets. Resolve that layout on Narval without overwriting it.
Test fixtures are not VLA performance evidence.

Not established: compatibility of the full CUDA/simulator/model stack, compatible
checkpoint availability, complete Linux environment, actual camera rendering,
model memory fit, insertion competence, or learning.

At the local-preparation handoff, changes were unstaged and uncommitted. The user
subsequently authorized committing/pushing the reviewed code and connecting to
Narval. The deployment and first remote checks are recorded below.

## Narval preflight, 2026-12-21

- Code commit: `071ed07d6fbbf9ba97335a2be1e5d22ad2757358`, pushed to GitHub and
  cloned at `/home/fjavid/projects/def-mmehride/fjavid/vla-adapt`.
- SSH login succeeded using the user's Duo phone approval. No passcode was needed.
- `StdEnv/2023` with `python/3.11.5`: all nine tests passed on the login node.
- Available accounts: `def-mmehride_cpu` and `def-mmehride_gpu`.
- Hardware inventory job `12895142`: completed in 18 seconds, exit `0:0`.
  Request: one full A100, two CPUs, 4 GiB host RAM, five-minute wall cap.
- `nvidia-smi` detected an A100-SXM4 with 40960 MiB memory and driver 580.178.04.
  `vulkaninfo` enumerated the NVIDIA A100 Vulkan device. This is not yet evidence
  of a rendered ManiSkill frame or a model rollout.
- The selected Python module has no torch, ManiSkill, SAPIEN, RLinf, OpenPI,
  JAX, or OmegaConf distributions installed.
- Pinned RLinf source was fetched into `external/RLinf`; `lock-upstream` verified
  `c663d6f32ecc251ce5c16ca7b09a86a5544bdbdf` with no tracked modifications.
- Raw evidence remains in the Narval checkout: `artifacts/login-doctor.json`,
  `artifacts/gpu-doctor-12895142.json`, `artifacts/hardware-12895142.log`, and
  `artifacts/upstream.json`.
- Login banner announces an external-network shutdown from December 23 through
  January 5, affecting logins and transfers. Verify the live notice before use.

Next executable step: prepare the compatible Linux runtime and offline assets
in project storage, then run the bounded simulator-only check from
`docs/narval.md`. The task-trained checkpoint and model rollout remain later
gates; no training has been started.
