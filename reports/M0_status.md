# M0: feasibility status

Status: the bounded simulator check passed on Narval, including both camera
views and the observation/action contract. Model loading and rollout remain
pending, so M0 is not complete.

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
no blockers. Batch 1 needed zero fixes; Batch 2 had one correction. The native
PhysX cache was absent on Narval and has now been linked to project storage
without overwriting an existing cache.
Test fixtures are not VLA performance evidence.

Not established: compatibility of the full model/training stack, compatible
checkpoint availability, model memory fit, insertion competence, or learning.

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

## Narval simulator check, 2026-12-21

- Installed a separate Linux `.venv` in the project checkout using Python 3.11.5.
  Main packages: torch 2.7.1+cu126, torchvision 0.22.1+cu126, ManiSkill 3.0.0b22,
  SAPIEN 3.0.1, NumPy 1.26.4, and OmegaConf 2.3.0. `uv pip check` passed for
  all 100 installed packages. Exact versions are in
  `requirements/narval-simulator.txt`; the setup is in `docs/narval.md`.
- Staged the official PhysX release in `artifacts/assets/.sapien/physx/` and
  linked the native home cache to it. Library SHA-256:
  `4c582a16509a71faf5592fe9708586dfcc7ab61ae932eabc1ddd81f290818706`.
  The Panda assets were supplied by the ManiSkill package; no additional robot
  assets were needed. No model weights or tokenizer were downloaded.
- First smoke job `12902201` stopped at the 20-second PyTorch preflight timeout.
  Diagnostic job `12902534` completed: torch import took 23.78 seconds and CUDA
  was available; the environment import completed after 55.84 seconds total.
  `doctor.py` now permits 120 seconds for that probe; other probes retain 20.
- Successful job `12902757`: `COMPLETED`, exit `0:0`, elapsed 25 seconds.
  Submitted with `sbatch --account=def-mmehride_gpu scripts/narval/smoke.sbatch
  --stage simulator`, using the checkout's `.venv`, `external/RLinf`, and
  `artifacts/assets`. Requested one A100, four CPUs, 64 GiB RAM, 15 minutes.
  The worker retained its 600-second cap and completed in 19.44 seconds.
- Source: project commit `e34840e` plus the probe-timeout correction above;
  RLinf remained clean at `c663d6f32ecc251ce5c16ca7b09a86a5544bdbdf`.
- Executed 20 control ticks in two zero-input chunks. The run stopped at its
  interaction cap, with no terminal event, no success, and zero reward. These
  inputs check simulator operation; they do not measure policy competence.
- Resolved task: `PegInsertionSideWideClearanceObserverWideWrist-v1`, robot
  `panda_wristcam_wide`, controller `pd_joint_delta_pos`. Assertions passed for
  eight actions, nine finite joint observations, the insertion instruction,
  and two RGB uint8 cameras of shape `(1, 384, 384, 3)`.
- Both saved views were visually inspected through a JPEG preview: the main
  view shows the Panda, peg, and target block; the wrist view shows the hole
  and table. Original PNGs remain in the remote run directory.
- Environment construction/reset took 8.81 seconds; 20 steps took 2.12 seconds.
  Slurm batch MaxRSS was 3,199,716 KiB. PyTorch peak allocated/reserved memory
  was 13,988,352 / 25,165,824 bytes; this excludes Vulkan and PhysX, so it is
  not the total GPU memory requirement and says nothing about model memory.
- SAPIEN warned about conventional Vulkan ICD discovery and used its fallback;
  rendering succeeded. An upstream Gymnasium wrapper deprecation warning also
  remains in the log. Neither warning stopped the run.
- Evidence: `artifacts/narval-12902757/` contains preflight, resolved settings,
  package versions, action trace, images, result, and worker log. Failure and
  diagnostic evidence remains under job IDs `12902201` and `12902534`; PhysX
  hashes and the package freeze are in `artifacts/`.

Nine tests passed locally and on Narval after the timeout correction. The pinned
torch installation resolved in a forced-reinstall dry run; the complete package
list dry run reported no changes. Claude independently reviewed the correction,
package pins, documentation, and copied evidence with no blockers and zero
review-driven fixes.

Next executable step:
install the compatible OpenPI runtime and identify a checkpoint with matching
Panda joint-control normalization, then run the separately bounded model check.
No training has been started.
