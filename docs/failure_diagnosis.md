# Inspect the SFT failure cases

The [offline analysis](../reports/sft_failure_analysis.md) separates excessive
gripper commands from measured finger separation. It cannot determine grasp or
alignment from the old logs. The new instrumentation and replay are prepared;
they have not yet run on Narval.

`--failure-diagnosis` runs the existing validation cases 200000 and 200009 with
their original policy seeds and 300-tick deadline. It is mutually exclusive with
`--validation-episodes`; normal evaluator defaults remain unchanged. Outputs
explicitly identify exploratory diagnosis, not new performance evidence.

Preview without model packages or output creation:

```bash
PYTHONPATH=src .venv/bin/python -m vla_adapt.evaluation \
  --rlinf external/RLinf --checkpoint artifacts/checkpoints/pi05_base_openpi \
  --failure-diagnosis --output artifacts/diagnosis-preview --dry-run
```

When Narval is reachable, pull the reviewed commit and submit:

```bash
sbatch scripts/narval/diagnose_sft.sbatch
```

The job requests one A100, four CPUs, 64 GiB RAM, and 30 minutes. Bounded staging,
tests, three 300-second evaluations, and a 30-second replay comparison have command
caps totaling 1,590 seconds. It reads the original base and both pilot checkpoints
under `artifacts/sft-pilot-13070725/training/`, using their generated pins. No
training, dataset loading, optimizer restoration, or expert takeover occurs.
There are at most 1,830 control ticks including native diagnostic fixtures.

Each policy tick gains `task_diagnostics` with native current flags and geometry.
All distances are metres; `peg_head_hole_x` is signed in the hole coordinate frame.
The native sustained-grasp flag requires five consecutive control ticks. Metrics
are read from the current `info` dictionary without another simulator query/step.
They remain outside policy inputs and the existing sparse reward.

Main and wrist images are saved at ticks 10/20/30/40/50/100/200/300 if reached,
alongside the existing initial/final views. The entire job writes at most 156 PNGs
including fixtures. It saves still frames, not videos. Per-episode summaries
record first-event times, occupancy counts, minimum distances, final values,
and actual snapshot ticks. They do not label a single causal failure stage.

Outputs go to a fresh `artifacts/failure-diagnosis-JOB/` directory, with separate
`base`, `evaluation-500`, and `evaluation-1000` reports, traces, and images.
`replay_parity.json` is written only after exact comparison with the original
matching cases and diagnostic completeness checks pass. Every scheduled snapshot
up to the actual stop tick must be present with both camera files; its recorded
state must equal the corresponding post-step state. Per-episode event summaries
must match the per-tick metrics. Cases are joined by environment seed, not episode index:
seed 200009 is episode 9 in the original evaluation and episode 1 in this replay.
Timing measurements can differ; actions, recorded physical outcomes, and
initial/final PNGs must match. A mismatch ends the job with an error and must be
investigated; the new observation code is not assumed to preserve native replay
until that check passes. Summaries from these chosen cases must not be used by
the ten-seed pilot checkpoint selector.

If only seed 200009 differs, inspect reset/reconfiguration behavior before
attributing drift to the policy: its position in the reset sequence changed.
New `episodes.csv` files include `purpose` and `policy` on every row, distinguishing
ordinary validation from `failure_diagnosis` even when a CSV is copied separately.
Older CSVs still require their accompanying `validation.json` for that context.
Snapshot scheduling and completeness are tested locally using the production
recording helper. Actual PNG capture and native metric values still need the GPU run.

The next scientific decision comes after inspecting these metrics and images.
Keep the frozen data/normalization/action contracts and original pilot results
unchanged until evidence supports a specific change.

Claude independently approved this local preparation with no blockers. That
approval does not certify the pending GPU execution or replay parity.
Claude also approved the local completeness and CSV changes with no blockers.
Local preparation is complete; execution is paused until Narval is available.
