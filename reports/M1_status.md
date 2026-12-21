# M1 status: demonstration validation passed; foundation incomplete

Updated 2026-12-21. The pinned insertion demonstrations passed the stored-data
integrity check on Narval. This completes the dataset preparation slice in
`TASKS/m1_demonstration_validation.md`, not the full M1 milestone or T03 episode
storage contract. No training was run.

## Observed results

CPU Slurm job `12906906` completed with exit `0:0` in **3 minutes 21 seconds**.
Validation itself took 195.59 seconds. The allocation was four CPUs, 16 GiB, and
a 20-minute cap; Slurm batch MaxRSS was 10,014,132 KiB (about 9.55 GiB).

- All **407 files / 9,823,582,255 bytes** matched their pinned source hashes.
- All **400 episodes / 28,681 frames** passed dimensions, finiteness, indices,
  timestamp, and normalized controller-bound checks. Episode lengths were 49–100.
- All **57,362 embedded camera images** decoded as 384×384 RGB.
- No identical complete episodes were found using state, action, and decoded
  camera content. This does not exclude partial overlap or similar scenes.
- Actions stayed within `[-1, 1]`; seven arm channels and one gripper channel
  were stored per tick. No source actions were modified during validation.

| Partition | Episodes | Frames |
|---|---:|---:|
| Training | 320 | 22,913 |
| Validation | 40 | 2,798 |
| Test | 40 | 2,970 |

The partitions are disjoint whole episodes, selected with the fixed seed-0 hash
ordering before any action windows. The new normalization uses only the 22,913
training frames, each tick once. It contains mean, population standard deviation,
and exact linear 1st/99th percentiles, computed in float64. It is separate from
the dataset-wide reference normalization used in the M0 compatibility run.

## Frozen inputs and outputs

Dataset: `RLinf/rlt-maniskill-PegInsertionSide-v1-400-succ`, revision
`2b92d5ef3fe274d30219130133f9e34c7ab91ebf`. Source and task compatibility limits
are documented in [demonstrations.md](../docs/demonstrations.md).

| Tracked manifest | SHA-256 |
|---|---|
| `manifests/insertion_demonstrations_source.json` | `6b9fe2aa90acd9a3481a68f9655c94cbf586d4ace0e6c4a97c7ada303e69038d` |
| `manifests/insertion_demonstrations_split.json` | `e3cf282552590fc77563e177f9be8a0b2ac127a5dc62968175adcaf9f2c769e2` |
| `manifests/insertion_train_norm_stats.json` | `b94d0120b6f19778611a4c733280390319d87078c77437cf535e097c48d7215c` |

On Narval, the dataset is under `artifacts/datasets/insertion-400`. The complete
report, episode fingerprints, partitions, and statistics are in
`artifacts/data-validation-12906906/`. The sibling `.log` and `-accounting.txt`
files record tests, progress, and Slurm accounting. Copies of these small
artifacts were retrieved locally, with the split/statistics hashes verified.

The runtime was Python 3.11.5, NumPy 1.26.4, Polars 2.2.0, and Pillow 13.0.0,
already pinned in `requirements/narval-pi05-inference.txt`. All 13 tests passed
on Narval. Locally, 10 passed and the three data-runtime tests skipped because
their packages are absent. Python/shell syntax and CLI help checks passed.

## Remaining gates

The source lacks reset seeds and scene/dynamics IDs, so these partitions do not
prove layout separation. It also lacks rewards, terminal flags, and the final
next observation; successful insertion and physical replay remain unverified.

Before controlled SFT, check normalization round trips, gripper sign, positive
joint deltas, native action-chunk parity, and training-loader episode/window
boundaries. Freeze separate online evaluation seeds, implement reward/termination
accounting, and profile a learner update. The machine-readable progress record
is [M1_checklist.json](M1_checklist.json).

Claude independently reviewed the implementation and final job evidence: no
blockers, ready to commit. Zero review-driven fixes were needed.
