# Native insertion data loader

The validation route uses pinned RLinf `pi05_rlt_maniskill_joint` configuration,
OpenPI's `create_torch_dataset`, `transform_dataset`, `TorchDataLoader`, and
`DataLoaderImpl`, plus LeRobot 0.3.3 for the source v2.1 dataset. No upstream code
or source data is patched. This validates loading; a learner update is separate.

## Partitions and windows

`manifests/insertion_demonstrations_split.json` remains the source of episode
membership. Each partition selects its original global frame indices with
PyTorch `Subset` before native `__getitem__` lazily constructs a window. The full
native dataset retains its original contiguous episode index table. A training
subset can request only training frames, and its windows stay in those episodes.

Do not pass our nonconsecutive episode IDs to LeRobot 0.3.3's `episodes=` argument:
it compacts its boundary table but later indexes that table with original IDs in
`_get_query_indices`. Keeping the full table and selecting frames avoids that
upstream indexing problem without renumbering episodes. Loading the full table
does not fit statistics or train on held-out episodes.

At 10 Hz, action offsets are 0 through 0.9 seconds (ten control ticks). Windows
stop at their episode boundary and repeat its last action for missing future
ticks. LeRobot supplies `actions_is_pad`, but native OpenPI repacking drops it.
The resulting targets include those repeated actions; this route does **not**
implement a padding-masked loss. Representation targets needing episode-end
masks will require an explicit mask-preserving path.

OpenPI receives an exact staged copy of the frozen training-only `norm_stats.json`.
The check compares every mean/std/q01/q99 field to that file before transforming
batches. LeRobot also aggregates source metadata statistics when opening the
dataset; those aggregated statistics are not used by OpenPI normalization.

## Dataset-only runtime additions

Keep `artifacts/venvs/pi05` and its archived runtime unchanged. Prepare a separate
package directory on the Narval login node, using the established Python:

```bash
test ! -e artifacts/loader-packages
uv pip install --python "$VLA_MODEL_PYTHON" --target artifacts/loader-packages \
  --no-deps --only-binary :all: --index-url https://pypi.org/simple \
  -r requirements/narval-loader-overlay.txt
tar -cf artifacts/loader-packages.tar --exclude='*/__pycache__' --exclude='*.pyc' \
  -C artifacts/loader-packages .
sha256sum artifacts/loader-packages.tar > artifacts/loader-packages.tar.sha256
sbatch scripts/narval/validate_loader.sbatch
```

The small requirements file lists exact additions over the frozen inference
runtime. It selects fsspec 2025.3.0 because datasets 3.6.0 requires that older
range; this override is active only in the loader job. The full LeRobot hardware,
video-codec, cloud-filesystem, and training dependency sets are not installed or
validated. Embedded PNG observations use the dataset/image path; no video is
decoded. Stock Transformers is never installed over RLinf's modified package.

The CPU job unpacks both archives on node-local storage and sets the overlay on
`PYTHONPATH`. Hugging Face Arrow caches also use node-local storage. All hub/data
access is offline. The job requests four CPUs, 32 GiB, and 30 minutes, with a
1,400-second validation timeout after bounded runtime unpacking and tests.

## Validation scope

The worker rechecks all pinned source files, then compares native windows with
source Parquet actions at three positions in every episode: first frame, final
complete ten-action window, and final frame. That is 1,200 windows across all
400 episodes. It checks original frame/episode IDs and exact repeat-last padding.
One two-example transformed batch per split includes its first and final frames;
checks cover action/state normalization, width-32 padding, RGB ranges/image masks,
and 200-token prompts. Actual output dtypes are recorded, not silently changed.
OpenPI's PyTorch `Observation.from_dict` returns images in BCHW order; RLinf's
inference observation class uses BHWC. The validation checks each native route
at its own boundary without inventing a common layout.

Narval CPU job `12993229` passed all 1,200 windows and three transformed batches,
with exact normalization agreement and all 16 regression tests passing. The job
took 91 seconds (66.96 worker seconds); MaxRSS was 12,872,152 KiB. Full evidence
is in `artifacts/loader-validation-12993229/`. An initial run (`12993206`) was
canceled during source hashing to correct the image-layout assertion.

Actions/state emerge as float64 because the frozen statistics are float64.
Images are float32. Learner integration must explicitly verify casting to its
compute dtype; this run does not establish forward/backward compatibility.
No weights, gradients, optimizer, checkpoint saving, or distributed loader
workers are exercised by this check.
