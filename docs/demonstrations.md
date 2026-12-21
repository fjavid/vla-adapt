# Insertion demonstration validation

The source is `RLinf/rlt-maniskill-PegInsertionSide-v1-400-succ`, revision
`2b92d5ef3fe274d30219130133f9e34c7ab91ebf`. Its 407 files total 9,823,582,255
bytes; 400 Parquet files contain embedded RGB images and 28,681 control ticks.
`manifests/insertion_demonstrations_source.json` pins every size and HF LFS
SHA-256 or Git blob SHA-1. Assets stay outside Git.

The dataset card names `PegInsertionSideWideClearance-v1`, matching the requested
task in the successful smoke run. The pinned RLinf collector and runtime use
the widened observer/wrist-camera variant, 10 Hz control, 100 Hz physics,
`pd_joint_delta_pos`, state width 9, and action width 8. These source defaults
support interface compatibility; the dataset does not contain the actual
collection command or simulator reset seeds. The card's action-chunk wording
is imprecise: each stored row holds one 8-value action, not a 10-action chunk.

## Run on Narval

Use the existing inference environment from `docs/pi05_on_narval.md`; validation
uses its NumPy, Polars, and Pillow packages and does not require LeRobot or GPUs.
From the project checkout on a login node:

```bash
export VLA_MODEL_PYTHON="$PWD/artifacts/venvs/pi05/bin/python"
PYTHONPATH=src "$VLA_MODEL_PYTHON" scripts/narval/download_demonstrations.py \
  --output artifacts/datasets/insertion-400
sbatch scripts/narval/validate_data.sbatch
```

The downloader verifies existing files, skips intact ones, and verifies each
new file before renaming its `.partial` download. Rerunning resumes at file
boundaries. A changed existing source file fails verification rather than being
replaced. Downloads need external network access; the CPU job is offline and
capped at 20 minutes with four CPUs and 16 GiB memory.

The CPU job runs the tests, then this command with a fresh output directory:

```bash
PYTHONPATH=src "$VLA_MODEL_PYTHON" -m vla_adapt.cli validate-data --task insertion \
  --dataset artifacts/datasets/insertion-400 \
  --output artifacts/data-validation-example
```

It checks source hashes, schema/episode metadata, exact frame/episode indices, 10 Hz timestamps,
float32 state/actions, finiteness, controller input bounds `[-1, 1]`, and every
embedded RGB image. Complete episode content hashes include numeric arrays and
decoded pixels, excluding IDs; identical complete episodes fail validation.
No success report is written if a check fails. Use normal Python, without `-O`.

## Split and normalization artifacts

`splits.json` assigns whole episodes by sorting SHA-256 of `0:episode_id`, then
taking 80/10/10 percent: 320 training, 40 validation, 40 test episodes. Never
construct overlapping action windows before applying these episode partitions.
Native training-loader integration must preserve the partition and episode ends.

`norm_stats.json` uses the OpenPI JSON field names, with 9 state and 8 action
dimensions. It fits **only training frames**, each stored tick weighted once,
using float64 mean/population standard deviation and exact linear 1st/99th
percentiles. It precedes model padding and action-window sampling. Upstream's
normalization utility instead operates on sampled action chunks; these are
deliberately separate statistics with explicit weighting. Training integration
and normalization round-trip checks remain to be implemented. The original
dataset-wide `norm_stats.json` stays unchanged and was used only for the base
model compatibility smoke run.

`validation.json` binds source, split, and normalization hashes and records
episode content hashes, image/frame counts, action ranges, and package versions.
Keep these outputs together; do not edit source data or generated partitions.
The successful Narval run's small outputs are frozen in
`manifests/insertion_demonstrations_split.json` and
`manifests/insertion_train_norm_stats.json`. See [M1 status](../reports/M1_status.md)
for verified hashes and run evidence.

## Limits

The source lacks reset seeds, scene/dynamics IDs, rewards, terminal flags, and
the final next observation. Episode disjointness does not establish disjoint
layouts or prove successful insertion. The pinned collector saves an observation
before its corresponding action and accepts only successful replays, but the
downloaded data alone cannot verify that history. Exact complete-episode duplicate
detection does not exclude partial trajectory overlap or near-duplicate scenes.

This validates stored demonstrations, not the complete physical action contract,
native training loader, online evaluation seed suite, learner updates, or M1.
