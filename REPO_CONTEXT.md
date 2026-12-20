# Repo Context

Repository-specific context for agents working in this repo.

Portable agent behavior lives in the files the agent setup installs and owns:

```text
AGENTS.md
CLAUDE.md
CODEX.md
GROK.md
GEMINI.md
WORKFLOW.md
.agents/skills/
```

Do not edit those to record anything about this project. They are overwritten on
update, and `scripts/sync_agent_instructions.py` fails if repo-specific content
appears in them. This file, `ARCHITECTURE.md`, and `RUNBOOK.md` are the places
project detail belongs.

Do not put feature-specific PRDs or current task instructions here either. Use
`SPECS/` and `TASKS/`.

## Project identity

<!-- One or two sentences: what this repository is, and what an agent should be
careful about. -->

TODO

## Domain terms

Vocabulary specific to this project. It belongs here and in `ARCHITECTURE.md`,
and must not appear in the portable agent instructions, which travel to other
projects unchanged.

`scripts/sync_agent_instructions.py` reads the block below and fails if any term
appears in a portable file. The list is the whole mechanism: an unlisted term is
an unguarded one.

**Only list terms distinctive enough not to collide with ordinary prose.** A word
like `policy` will flag legitimate text such as "commit policy", and a check that
cries wolf gets switched off -- after which nothing is guarded. Ambiguous words
are better left to review judgement than enforced badly.

One term per line inside the markers. The list is wrapped in an HTML comment so
it does not render.

<!-- BEGIN DOMAIN TERMS -->
<!--
-->
<!-- END DOMAIN TERMS -->

## Repository boundaries

<!-- Directories agents must not modify without being asked: generated outputs,
datasets, checkpoints, vendored code. -->

TODO

## Commit safety

<!-- Anything unusual about committing here: paths that must never be staged,
large artifacts, required checks. -->

TODO
