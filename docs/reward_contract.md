# Reward, deadline, and evaluation contract

The nominal insertion task uses the native instantaneous `has_peg_inserted`
predicate. There is no added stability requirement or reward shaping. Reward is
one at the first successful control tick and zero otherwise. Evaluation stops
immediately on success or native terminal failure, discarding the rest of the
predicted chunk. A success on the last allowed tick counts as success.

The proposed pilot deadline is 300 ticks at 10 Hz (30 simulated seconds). It is
fixed before this check and has not been tuned. Deadline exhaustion ends the task
and forbids bootstrapping. A shorter collection cutoff only ends data collection;
it permits bootstrapping from the saved final observation. Automatic reset is
disabled. An unexpected native timeout before the declared deadline is an error.
Remaining task ticks are recorded separately as task context; the reference base
policy does not consume time. A future finite-horizon critic must use that context.

`manifests/insertion_reward_contract.json` records these choices. Discount is
0.99 per control tick; a reward at tick n contributes `0.99 ** (n - 1)`. Episode
reports contain both discounted and undiscounted returns. Unit checks include
hand-computed returns and success/failure/deadline/cutoff endings inside a chunk.
They validate evaluator accounting, not an RL critic target implementation.

## Fixed online seeds

`manifests/insertion_online_seeds.json` reserves 100 development seeds, 100
validation seeds, and 100 test seeds in separate integer ranges. Three additional
seeds belong only to diagnostics. The sampling RNG seed is environment seed plus
1,000,000 and is reinitialized per episode, so preceding episodes cannot consume
its noise stream. Different seeds do not prove different geometry. The original
demonstrations lack reset seeds, so separation from their scenes is unverified.

This bounded run uses only the first two validation seeds. Test seeds are reserved
and unexecuted. Two episodes are integration evidence, not a success-rate estimate
or a checkpoint-selection study. Nominal upstream dynamics and train-only
normalization are used; expert takeover and RLT routing are disabled.

## Run and evidence

```bash
PYTHONPATH=src .venv/bin/python -m vla_adapt.evaluation \
  --rlinf external/RLinf --checkpoint unused --output artifacts/unused --dry-run
sbatch scripts/narval/evaluate.sbatch
```

The job uses one A100, four CPUs, 48 GiB CPU RAM, and a 20-minute Slurm limit.
Runtime and checkpoint staging each have 180-second caps, followed by tests and
a 780-second worker limit. The worker verifies the pinned checkpoint digest and
allows at most 610 total control ticks across diagnostics and policy episodes.

Three simulator diagnostics precede model loading: a native three-tick deadline,
a two-tick collection cutoff, and a peg placed at its native goal before stepping.
The last is an arranged success fixture. It exercises the real success/reward
path but is never counted as learned policy performance. Native terminal failure
handling is tested with a mock; no actual failure event is manufactured here.

Each episode records unclipped issued actions, bounded controller inputs, public
joint states before/after each tick, native and project flags, rewards, remaining
time, action owner, and initial/final camera snapshots. `episodes.csv` contains
only policy episodes; diagnostics are separate. No replay dataset or all-frame
image archive is claimed. Resolved settings, code/manifest/checkpoint hashes,
package versions, timing, and PyTorch memory peaks accompany the results.

Narval job `12995555` completed with exit `0:0` in 145 seconds. All 18 tests
passed. Diagnostics used six ticks; both frozen-base validation episodes reached
the 300-tick deadline with zero reward and no success (606 ticks total). The
arranged fixture succeeded in one tick and is excluded from policy results.
Runtime evidence is under `artifacts/evaluation-12995555/`. Claude independently reviewed code and runtime evidence: no blockers.
