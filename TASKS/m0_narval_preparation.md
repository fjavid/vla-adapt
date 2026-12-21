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
- Simulation only. The local batches excluded downloads and jobs. The user
  subsequently authorized installing the Narval simulator runtime/assets and
  running the bounded GPU check. Training remains outside this task.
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
- 2026-12-21: Remote simulator validation and timeout correction by Codex,
  reviewed by Claude; no blockers and zero review-driven fixes. Nine tests
  passed locally and on Narval; GPU job `12902757` passed the 20-tick check.
- 2026-12-21: Base-model preparation and validation by Codex, reviewed by Claude;
  no blockers and zero review-driven fixes. CPU conversion and GPU model jobs
  passed, along with nine tests locally and in the Narval inference runtime.

## Final acceptance criteria

- [x] Both local batches pass independent review and targeted checks.
- [x] The user has exact commands for the first cluster checks in `docs/narval.md`.
- [x] Missing checkpoint/runtime assets and unverified GPU behavior are explicit.
- [x] No remote connection or GPU job was started before the handoff notice.

## Remote simulator validation

Status: GPU validation and independent review passed. Codex implemented;
Claude reviewed with no blockers.

Install the simulator subset in project storage, stage the PhysX library for
offline compute nodes, run the existing single-environment 20-tick check, and
inspect both rendered cameras. Record resolved packages and actual failures.
The first Narval smoke attempt hit the 20-second PyTorch preflight timeout;
a diagnostic measured successful PyTorch/CUDA initialization in 23.8 seconds.
Increase that probe to 120 seconds while preserving the 600-second worker cap.
No checkpoint downloads, learned-policy claims, or training are part of this run.

Job `12902757` completed all 20 ticks with the expected observations/actions;
both camera views were visually checked. Package versions are recorded in
`requirements/narval-simulator.txt`. See `reports/M0_status.md` for evidence,
the failed first attempt, and the limits of these results.

## Remote acceptance

- [x] Confirm account/allocation, filesystem paths, modules, driver, and GPU access.
  Completed on Narval; job `12895142` recorded an A100 and NVIDIA Vulkan device.
- [x] Install/freeze the simulator subset and stage the native PhysX cache.
- [x] Install the inference runtime and stage the tokenizer.
- [x] Run headless simulator rendering in an allocated GPU job.
- [x] Obtain/prepare base weights and task-interface normalization with provenance.
  This does not establish a task-trained checkpoint or its matching training stats.
- [x] Run a real model rollout and record memory, time, and observed behavior.

## Base-model compatibility validation

Status: GPU check and independent review passed. Codex implemented; Claude
reviewed with no blockers. Authorized by the user after the simulator check.

Scope: prepare an isolated inference environment, stage the official π0.5 JAX
base with fixed GCS object generations/checksums, convert it using the pinned
RLinf converter, and run the existing bounded 20-tick model check on Narval.
Use the pinned reference dataset's nine-state/eight-action normalization to
exercise the intended Panda interface. These stats do not establish that the
base weights were trained for this task. Disable RLT modules and expert takeover.

Record conversion provenance, hashes, actual model loading/inference time and
memory, and the action trace. Preserve the working simulator environment.
Codex implements; Claude reviews changes before commit/push. No training or
insertion-performance claim is in scope.

CPU conversion job `12903746` and GPU model job `12903974` completed with exit
`0:0`. The model generated two ten-action chunks and executed all 20 ticks with
finite actions and no clipping. Package pins, original object generations,
source checksums, converted weight hashes, and measured timings/memory are saved.
The base model did not insert the peg. See `reports/M0_status.md` for details.
