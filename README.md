# VLA adaptation research

Simulation research on adapting a frozen vision-language-action model to
unfamiliar robot dynamics. The [research spec](SPECS/vla_rl_research_implementation_plan.md)
describes the broader study. The official π0.5 base model has loaded on Narval
and completed a 20-step simulator check with valid actions. An insertion-trained
checkpoint is still pending; this is not an insertion-skill result.

Local inventory and tests need only Python 3.9+:

```bash
PYTHONPATH=src .venv/bin/python -m vla_adapt.cli doctor --profile smoke
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
```

The GPU runtime targets Linux/Python 3.11 and the audited RLinf revision. See
[RUNBOOK.md](RUNBOOK.md) for operational commands and
[docs/upstream_audit.md](docs/upstream_audit.md) for source findings.

The [Narval handoff](docs/narval.md) covers offline assets, dry runs, and the
bounded Slurm smoke job. See [M0 status](reports/M0_status.md) for what remains
unverified. The [π0.5 setup](docs/pi05_on_narval.md) records the model environment
and checkpoint conversion. Training memory requirements remain unmeasured.

[Demonstration validation](docs/demonstrations.md) describes the pinned dataset,
whole-episode splits, and training-only normalization for the next stage.
All 400 episodes passed stored-data validation on Narval; see
[M1 status](reports/M1_status.md) for evidence and the remaining foundation work.

The [action contract](docs/action_contract.md) passed physical joint/gripper,
normalization, and native chunk-parity checks on Narval. The
[native loader check](docs/native_loader.md) covers frozen episode partitions,
action windows, and model-input batches. Neither check performs training.

A [fixed evaluator](docs/reward_contract.md) passed success/deadline/cutoff checks;
both bounded frozen-base validation episodes reached the deadline without success.
A [one-update SFT probe](docs/learner_probe.md) also passed on one A100, updating
only the action expert and preserving all backbone weights. Its peak allocated
GPU memory was 17.41 GiB. Full task preparation and training remain pending.
