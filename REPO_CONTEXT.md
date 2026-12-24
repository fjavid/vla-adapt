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

Research on RL adaptation of pretrained robot vision-language-action models,
initially using RLinf, π0.5, and ManiSkill peg insertion. All robot interaction
is simulated. The likely execution target is the Alliance's Narval cluster;
connect as `fjavid@narval.alliancecan.ca` with the user available for Duo.
Current code supports bounded M0/M1 feasibility checks. Simulator rendering and a bounded
official π0.5 base-model rollout have passed on one Narval A100. The base uses
the intended Panda interface but is not task-trained. Insertion competence remains
unverified. A one-update action-expert SFT probe, a 16-update checkpoint smoke,
and a 1,000-update pilot over all training episodes have passed their runtime checks;
an insertion-skilled common checkpoint remains pending.
The pinned 400-episode demonstration dataset has passed stored-data validation;
whole-episode partitions and train-only normalization are frozen in `manifests/`.
Physical action checks, normalization round trips, and native chunk parity passed
in Narval job `12992534` (53 ticks); see `docs/action_contract.md`. Native loader
window/batch checks passed in CPU job `12993229` (1,200 windows, all 400 episodes).
Native repacking drops the tail-padding mask, and normalized state/actions emerge
as float64. Explicit float32 casting and a native one-update SFT probe passed in
job `12995724`, preserving all vision/language backbone weights. Fixed reward and
online seed contracts are recorded; evaluator job `12995555` passed diagnostics
and two validation episodes, both with zero success. Test seeds remain unused.
Job `13000734` saved action-expert/AdamW/RNG checkpoints and reproduced updates
9–16 exactly after a fresh-process restart from update 8. It used 24 physical
policy updates in total. Job `13068863` loaded that checkpoint into native
evaluation with exact post-cast copies and unchanged frozen parameters. The same
two validation episodes returned zero success, matching the base result; clipping
increased, mostly for the gripper. The checkpoint format requires the original
base and project loader. Job `13070725` completed 1,000 fresh action-expert SFT
updates over all 320 training episodes and evaluated base/500/1000 on ten shared
validation seeds. Each scored 0/10. Fixed training-probe loss fell from 0.1012 to
0.0476, while clipping rose from 0.17% to 2.04% and 9.17%. The declared tie-break
selects update 500 provisionally; update 1000 is the final training checkpoint.
Both remain on Narval. See `reports/sft_pilot.md` and the explicitly provisional
`manifests/insertion_sft_pilot_selected_checkpoint.json`. Inspect failed rollouts
and gripper behavior before expanding the training budget. M1 remains partial.

On 2026-12-24, local failure analysis found that 97% of update-1000 excessive
closing commands followed finger separation below 1 mm. Most rollouts spend long
periods closed, below the central demonstration finger-position range. This
suggests inspecting grasp acquisition/retention, but no grasp/contact conclusion
is supported without native task metrics or images. See `reports/sft_failure_analysis.md`.
`TASKS/m1_failure_diagnosis.md` prepares an opt-in replay of seeds 200000/200009
under base/500/1000, recording native grasp/alignment measurements and intermediate
images with a post-run parity check. Narval SSH currently times out during the
announced shutdown: this diagnostic replay has not run. Resume with that task;
do not increase training or claim the new telemetry has been validated on GPU.
Local follow-up now checks that diagnostic replays contain all reached snapshot
times, both camera files, matching post-step state, and consistent summaries.
New CSV rows include run purpose and policy. The local suite has 31 passes and
six runtime-dependent skips; native images/metrics and replay parity remain
pending. After the reviewed local preparation, wait for Narval to return.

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

Do not change external RLinf source, datasets, or checkpoints implicitly.
Run outputs go in ignored `artifacts/`. Preserve `SPECS/` and `TASKS/` as project
documentation. Installed agent instructions and skills remain local and ignored.

## Commit safety

<!-- Anything unusual about committing here: paths that must never be staged,
large artifacts, required checks. -->

Keep agent setup, `.venv/`, model weights, datasets, generated logs, credentials,
and Duo codes out of Git. The user has authorized necessary scripts/tests and
committing/pushing independently reviewed project changes to `origin/main`
without repeated confirmation. Ask before destructive actions or force pushes.
