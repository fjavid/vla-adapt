# M0: local preparation

Status: local preparation complete and reviewed; Narval validation pending.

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

Not established: CUDA/Vulkan compatibility on Narval, compatible checkpoint
availability, complete Linux environment, rendering, memory fit, insertion
competence, or learning. No SSH connection, asset download to Narval, or cluster
job has been started for this milestone.

At the local-preparation handoff, changes were unstaged and uncommitted. The user
subsequently authorized committing/pushing the reviewed code and connecting to
Narval. Cluster validation remains pending.

Next executable step: connect with the user available for Duo, inspect the
allocation/modules/storage, then follow `docs/narval.md`. Start with the login
inventory and a simulator-only GPU allocation before the model rollout.
