# VLA adaptation research

Simulation research on adapting a frozen vision-language-action model to
unfamiliar robot dynamics. The [research spec](SPECS/vla_rl_research_implementation_plan.md)
describes the broader study. Current work prepares the first Narval feasibility
run; there are no training results or established GPU requirements yet.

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
unverified. Preparation code does not establish that one A100 is sufficient.
