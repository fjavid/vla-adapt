# Task: Prepare the first Narval feasibility run

## Source spec

`SPECS/vla_rl_research_implementation_plan.md`, M0 and T01, with only the
observation/action checks needed to run a bounded smoke test.

## Overall goal

Prepare locally testable code and a documented Slurm job for the first real
ManiSkill / π0.5 run. Notify the user before connecting to Narval for Duo.
Local completion is readiness for cluster validation, not completion of M0.

## Global constraints

- Style: `mvp`. Codex implements; Claude independently reviews each batch.
- Simulation only. No training, large asset downloads, or job submission here.
- Use RLinf commit `c663d6f32ecc251ce5c16ca7b09a86a5544bdbdf`, verified with Git.
- Inspect source before using its interfaces. Preserve the joint-control task.
- Separate simulator checks, base-model compatibility, and task-trained runs.
- Explicit interaction and wall-time caps; no silent checkpoint substitution.
- Local preparation was completed without committing. The user subsequently
  authorized committing, pushing, and connecting to Narval for the handoff.

## Batches

### Batch 1: Environment and upstream provenance

Status: passed local validation and independent review

Scope: package/CLI skeleton, dependency-free hardware inventory, exact upstream
revision verification, source audit, initial tests, and local usage docs.

Implementation steps:

1. Record the audited upstream revision and asset-source revisions in a JSON
   lock file; JSON keeps the cluster inventory usable before dependencies exist.
2. Implement `doctor` and `lock-upstream` without importing the GPU stack.
3. Record missing capabilities as missing, and fail required GPU checks.
4. Document the local interpreter and the intended Linux Python 3.11 runtime.

Validation: CLI inventory round trip; temporary real Git repository checks for
matching, mismatched, and modified upstream code; required-GPU failure.

Review notes: Claude found no blockers. Three local tests passed. No fixes needed.

### Batch 2: Bounded smoke run and Narval handoff

Status: passed local validation and independent review; ready for Narval

Scope: smoke CLI/worker, native upstream model/environment integration, Slurm
script, offline asset requirements, focused tests, and M0 status report.

Implementation steps:

1. Provide a dry run that imports no GPU packages and launches nothing.
2. Run one environment with the audited joint-observation wrapper; check camera,
   proprioception, and action dimensions. Stop at terminal or interaction cap.
3. Load an explicitly selected base or full Stage-1 checkpoint with matching
   normalization; use native decoded actions without a second normalization.
4. Enforce the wall budget around the worker process, including model loading.
5. Prepare a one-GPU Slurm smoke job; mark resource requests as unmeasured.
6. Explain online preparation vs offline compute jobs and record remote gates.

Validation: dry-run CLI, asset checks, budget/terminal behavior with a test
double, process timeout, and shell syntax. These are local software checks;
only an actual Narval run can establish rendering/model/GPU feasibility.

Review notes: Claude approved the initial implementation and the subsequent
SAPIEN cache-path correction. Nine local tests and shell/Python syntax checks
passed. One non-blocking operational note remains: inspect any existing native
PhysX cache before linking shared assets; resolve its layout during Narval setup.

## Review history

- 2026-12-20: Batch 1 implemented by Codex, reviewed by Claude; no blockers,
  zero fixes. All three local tests passed. GPU feasibility remains untested.
- 2026-12-20: Batch 2 implemented by Codex, reviewed by Claude; no blockers on
  initial review. A final source check found the native SAPIEN cache requirement.
- 2026-12-20: Batch 2 fix 1 by Codex, re-reviewed by Claude; no blockers.
  Nine tests passed, including the native-cache regression. No further fixes.

## Final acceptance criteria

- [x] Both local batches pass independent review and targeted checks.
- [x] The user has exact commands for the first cluster checks in `docs/narval.md`.
- [x] Missing checkpoint/runtime assets and unverified GPU behavior are explicit.
- [x] No remote connection or GPU job was started before the handoff notice.

## Remote acceptance, still pending after local preparation

- [x] Confirm account/allocation, filesystem paths, modules, driver, and GPU access.
  Completed on Narval; job `12895142` recorded an A100 and NVIDIA Vulkan device.
- [ ] Install and freeze the compatible Linux runtime; stage tokenizer/PhysX assets.
- [ ] Run headless simulator rendering in an allocated GPU job.
- [ ] Obtain/prepare compatible weights and normalization with recorded provenance.
- [ ] Run a real model rollout and record memory, time, and observed behavior.
