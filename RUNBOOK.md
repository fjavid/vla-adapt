# Runbook

Commands and operating procedures for this repo.

## Environment

<!-- How to get a working environment: interpreter, virtualenv path, install
command. Agents use the exact interpreter named here. -->

Local inventory/tests: `.venv/bin/python` (currently Python 3.9.6), with
`PYTHONPATH=src`. These commands do not need CUDA or model packages.

The real smoke worker targets Linux/Python 3.11 in an RLinf environment on
Narval. The local macOS virtualenv must not be copied to the cluster.

## Tests

<!-- The targeted command and the full command, with expected runtime, so an
agent can choose the cheap one during development and the slow one before a
handoff. -->

```bash
# local suite (seconds; no GPU experiments)
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
```

The three data-runtime tests and three Torch checkpoint/probe tests skip locally when their
packages are absent. The Narval inference environment runs all tests, including
synthetic dataset validation and AdamW continuation. See [demonstration validation](docs/demonstrations.md) for
the pinned download and offline CPU Slurm job.

## Common tasks

<!-- Build, lint, format, run, evaluate. One line each. -->

```bash
PYTHONPATH=src .venv/bin/python -m vla_adapt.cli doctor --profile smoke
PYTHONPATH=src .venv/bin/python -m vla_adapt.cli lock-upstream --rlinf /path/to/RLinf
```

The second command verifies an existing checkout against `upstream.lock.json`;
it does not download or change upstream code.

## Narval smoke run

The deployed checkout is `/home/fjavid/projects/def-mmehride/fjavid/vla-adapt`.
Use `def-mmehride_gpu` for GPU jobs and `module load python/3.11.5` with
`StdEnv/2023`. The checkout's `.venv/bin/python` has the simulator runtime;
`requirements/narval-simulator.txt` records its resolved versions. The separate
inference runtime is `artifacts/venvs/pi05/bin/python`; its setup and checkpoint
conversion are in [docs/pi05_on_narval.md](docs/pi05_on_narval.md). The bounded
single-GPU SFT path uses this runtime plus the dataset overlay; distributed/RL
training remains unvalidated. Pinned RLinf source is in `external/RLinf`
and assets are in `artifacts/assets`. See [M0 status](reports/M0_status.md) for
the successful 20-tick GPU check and its limitations.

Follow [docs/narval.md](docs/narval.md) to prepare the Linux runtime, assets, and
allocation. `scripts/narval/smoke.sbatch` runs only in a Slurm job. It first
checks GPU visibility, then launches a bounded simulator or model check.

Local command planning requires no installed RLinf or GPU packages:

```bash
PYTHONPATH=src .venv/bin/python -m vla_adapt.cli smoke --stage simulator \
  --rlinf /path/to/RLinf --asset-root /path/to/assets --dry-run
bash -n scripts/narval/smoke.sbatch
```

Each actual smoke run needs a new output directory. Run artifacts are ignored.
The full wall cap includes the worker's imports, hashing, loading, and rollout.

## Action and loader validation

[Action contract](docs/action_contract.md) documents the successful physical
controller/transform/chunk check and runtime archive preparation. After packaging,
`sbatch scripts/narval/validate_action.sbatch` runs the bounded A100 probe.
[Native loader](docs/native_loader.md) documents dataset-only dependency additions
and `sbatch scripts/narval/validate_loader.sbatch`, a bounded CPU window/batch check.
Both jobs unpack runtimes on node-local storage; the established inference
environment is unchanged. These checks do not run training.

## Fixed evaluation and learner probe

[Reward contract](docs/reward_contract.md) defines the 300-tick nominal deadline,
fixed seed ranges, and cutoff semantics. `sbatch scripts/narval/evaluate.sbatch`
runs diagnostics and two frozen-base validation episodes with no auto-reset.
Use `python -m vla_adapt.evaluation --help` for its local dry-run arguments.

[Learner probe](docs/learner_probe.md) describes
`sbatch scripts/narval/learner_probe.sbatch`: one fp32 action-expert SFT update on
one training window, keeping the vision/language backbone frozen. It uses the
existing runtime and loader overlay, records phase profiles, and discards updated
weights. Full-model fine-tuning and research training remain separate work.

[SFT checkpoint smoke](docs/sft_checkpoint_smoke.md) describes
`sbatch scripts/narval/sft_smoke.sbatch`: 16 action-expert updates and a fresh-process
resume from update 8. It saves weights, AdamW state, RNGs, and contract hashes,
then requires exact continuation agreement. The saved format requires the pinned
base checkpoint. [Saved-policy evaluation](docs/sft_evaluation.md) documents
`sbatch scripts/narval/evaluate_sft.sbatch`, which loads the pinned update-16
checkpoint through `--sft-checkpoint` and evaluates the same two validation seeds.

[Full-training-split pilot](docs/sft_pilot.md) documents
`sbatch scripts/narval/sft_pilot.sbatch`: 1,000 action-expert updates, saved policies
at 500/1000, and ten shared validation seeds for both checkpoints and the base.
The predeclared success/earlier-step rule chooses a provisional trained checkpoint.

[Failure diagnosis](docs/failure_diagnosis.md) describes the offline trace analysis
and `sbatch scripts/narval/diagnose_sft.sbatch`. The prepared job observes existing
failure cases without training; Narval execution and native replay parity remain
pending. Results and limits are in [the analysis report](reports/sft_failure_analysis.md).

## Agent instruction check

Verifies that `AGENTS.md` is in sync with the agent-specific files, and that no
repo-specific content has leaked into the portable ones.

```bash
python3 scripts/sync_agent_instructions.py --check   # report only
python3 scripts/sync_agent_instructions.py           # fix staleness
```
