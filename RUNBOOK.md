# Runbook

Commands and operating procedures for this repo.

## Environment

<!-- How to get a working environment: interpreter, virtualenv path, install
command. Agents use the exact interpreter named here. -->

TODO

## Tests

<!-- The targeted command and the full command, with expected runtime, so an
agent can choose the cheap one during development and the slow one before a
handoff. -->

```bash
# targeted
TODO

# full suite (runtime: TODO)
TODO
```

## Common tasks

<!-- Build, lint, format, run, evaluate. One line each. -->

TODO

## Agent instruction check

Verifies that `AGENTS.md` is in sync with the agent-specific files, and that no
repo-specific content has leaked into the portable ones.

```bash
python3 scripts/sync_agent_instructions.py --check   # report only
python3 scripts/sync_agent_instructions.py           # fix staleness
```
