# Architecture

How this codebase is put together. Agents read this before changing anything.

Keep project-specific vocabulary here rather than in the portable agent files.
Terms listed in `REPO_CONTEXT.md` under "Domain terms" are enforced out of those
files by `scripts/sync_agent_instructions.py`.

## Overview

<!-- What the system does, and the path a request or run takes through it. -->

A small project package orchestrates bounded checks around pinned RLinf code.
Local commands use the standard library; the separate GPU worker imports the
Linux ML/simulator stack only after launch. Fixed evaluation and a one-update
SFT probe support feasibility checks. A bounded multi-step SFT runner checks
checkpoint continuation. A full-training-split pilot adds fixed-budget checkpoints
and shared-seed validation selection; it has not established insertion competence.
Full task preparation and research RL remain pending.

## Modules

<!-- The handful of files or packages that matter, and what each owns. -->

- `cli.py`: inventory, source verification, smoke, and demonstration validation.
- `doctor.py` / `provenance.py`: hardware/dependency and source/asset records.
- `smoke.py`: dry-run planning, subprocess wall cap, single-episode tick loop.
- `gpu_smoke.py`: native RLinf model/environment integration and observations.
- `action_validation.py`: bounded physical controller, transform, and native
  chunk-execution parity checks; handles controller replacement after reset.
- `loader_validation.py`: selects original global frame indices from frozen
  episode splits, then checks native LeRobot/OpenPI windows and input batches.
- `evaluation.py` / `evaluation_gpu.py`: finite task rewards/endings, fixed
  validation seeds, diagnostic fixtures, and frozen base/SFT policy records.
- `policy_checkpoint.py`: pinned SFT-to-evaluation loading, inference dtype
  conversion, configuration checks, and frozen parameter invariance.
- `learner_probe.py`: one native action-expert SFT update, parameter ownership,
  frozen-weight fingerprints, and phase timing/memory checks.
- `sft_smoke.py` / `training_checkpoint.py`: bounded native SFT, action-expert/AdamW
  checkpoints tied to the original base, RNG restoration, and exact continuation checks.
- `sft_pilot.py`: training-episode sampling, scheduled updates, fixed in-sample
  loss probes, checkpoint pins, and declared validation-based pilot selection.
- `rollout_diagnostics.py`: offline gripper/trace analysis, native task-metric
  serialization, independent event summaries, and selected-case replay comparison.
- `scripts/narval/smoke.sbatch`: one-node Slurm entry point.
- `demonstrations.py`: pinned source integrity, complete-episode partitions,
  image/numeric checks, and train-only normalization; imports CPU data packages
  only when validating a dataset.

## Data and artifacts

<!-- Datasets, generated outputs, checkpoints, schemas. Which are inputs, which
are derived, and which must never be edited by hand. -->

`upstream.lock.json` records audited source revisions and runtime targets.
`artifacts/` holds ignored run logs, resolved settings, hashes, images, and action
traces. Large assets and external checkouts belong outside Git. The research
roadmap is in `SPECS/`; executable preparation tasks are in `TASKS/`.
Small source/split/normalization manifests are tracked under `manifests/`.

## Invariants

<!-- Properties that must hold, and what breaks if they do not. This is the most
useful section for an agent: it is where subtle logic gets documented before
someone "simplifies" it. -->

The initial task has eight Panda joint-control actions, nine observed joint
positions, two RGB cameras, and ten predicted/executed actions per full chunk.
Native model outputs are already in controller units. Stop each episode at its
first terminal event, and enforce both interaction and wall-time budgets.
Simulator-only checks and base-weight loading never count as task competence.
Demonstration partitions contain whole episodes. Fit controlled-experiment
normalization on training frames only; preserve the separate upstream reference
statistics used for the compatibility smoke run.
Native action windows repeat the last action at episode ends. The current native
repacking drops the padding mask; no masked training-loss claim follows from
loader validation. Keep original global episode indices when selecting splits.
The finite task deadline forbids bootstrapping; an artificial collection cutoff
permits it from the true final observation. Diagnostics never count as policy
performance, and reserved test seeds are not used for preparation.
