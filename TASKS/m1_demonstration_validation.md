# Task: Validate the insertion demonstrations

## Source spec

`SPECS/vla_rl_research_implementation_plan.md`, dataset integrity and episode
splitting in M1 / T03. This is preparation for controlled SFT, not all of M1.

## Overall goal

Validate the pinned 400-episode dataset on Narval, freeze disjoint episode
partitions, and calculate normalization using only training episodes.

## Global constraints

- Style: `mvp`. Codex implements; Claude independently reviews.
- Preserve source data, reference normalization, upstream code, and model weights.
- Use the pinned Hugging Face revision in `upstream.lock.json` (9.82 GB).
- Default to deterministic 80/10/10 episode partitions with seed 0. Split before
  any action windows. Fail on duplicate complete episode content.
- Dataset episodes do not establish disjoint simulator seeds/layouts: the source
  lacks that metadata. Reward, terminal state, and success cannot be reverified
  from its stored columns. Keep these limits explicit.
- Heavy data validation runs in a bounded CPU Slurm job; no training in this task.

## Batches

### Batch 1: Pinned data validation and split artifacts

Status: full-data validation and independent review passed

Scope: source manifest and downloader, validation CLI, focused tests, CPU job,
usage documentation, and an evidence-based M1 status report.

Implementation steps:

1. Verify every source file against pinned size and HF SHA-256 or Git blob hash.
2. Validate metadata, episode/frame indices, timestamps, numeric dimensions and
   finiteness, normalized controller bounds, and decode every RGB image.
3. Reject duplicate episode content; freeze train/validation/test episode IDs.
4. Fit mean, population standard deviation, and exact 1st/99th percentiles from
   training frames only (one weight per stored tick, before padding/windowing).
   Preserve upstream dataset-wide statistics separately.
5. Run the full dataset on Narval; record counts, hashes, job evidence, and limits.

Validation: synthetic end-to-end dataset, deterministic disjoint splits,
held-out data excluded from statistics, duplicate episodes rejected, and the
full pinned dataset. Existing tests and shell syntax must still pass.

Review notes: Claude found no implementation or evidence blockers. All 13 tests
passed on Narval; job `12906906` passed the full dataset. Zero review-driven fixes.

## Review history

- 2026-12-21: Codex implemented the validation path. Claude's initial review found
  no implementation blockers; no fixes requested.
- 2026-12-21: Claude reviewed the completed job artifacts, frozen manifests, and
  final documentation: no blockers, ready to commit. Zero review-driven fixes.

## Final acceptance criteria

- [x] All pinned files and all stored frames/camera images pass validation.
- [x] Disjoint, reproducible partitions and train-only normalization are saved.
- [x] Evidence and remaining physical-interface/training gates are explicit.
- [x] Independent review passes; changes are ready for the authorized commit/push.
