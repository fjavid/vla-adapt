# Task: Small SFT run and checkpoint continuation

Source: common checkpoint preparation and resume gates in
`SPECS/vla_rl_research_implementation_plan.md`. Style: mvp.
Codex implements; Claude independently reviews.

## Scope and budget

- Run 16 native action-expert-only SFT updates, batch size one, fp32 parameter
  storage, frozen vision/language parameters, gradient checkpointing, RLT off.
  Retain the proven AdamW settings: learning rate 2.5e-5, betas (0.9, 0.95),
  epsilon 1e-8, weight decay 1e-10, gradient clipping at 1, no scheduler.
- Use one complete ten-action window from each of the first 16 training episodes
  in the frozen split, centered within the episode. Fixed order, no tail padding.
  Native full-width 10x32 flow-matching loss and training image augmentations.
- Save at updates 8 and 16. In a fresh process, restore update 8 and repeat updates
  9–16. Total physical optimizer calls: 24; final policy depth: 16 updates.
- Compare continuation losses, weights, AdamW state, RNG state, and counters
  exactly on the same runtime/GPU. Reject incompatible contracts on resume.
- One A100, 64 GiB host RAM, 25-minute allocation, two 500-second workers,
  checkpoint storage below 20 GiB. No simulator interactions or held-out examples
  for updates or selection.
- Preserve all pinned source assets and manifests. Save action-expert weights
  plus optimizer/RNG state, with the required base checkpoint hash; this is a
  project SFT checkpoint, not a standalone RLinf Stage-1 actor directory.
- This checks training persistence, not insertion skill or a complete SFT recipe.

## Batch 1: Bounded training, saving, and fresh-process resume

Status: passed

Implement a local dry-run, native training runner, checkpoint contract checks,
and a bounded Slurm entry point. Test checkpoint continuation with a small CPU
model and incompatible-contract rejection. Run the actual 16-update experiment
and fresh-process continuation on Narval. Record losses, parameter invariance,
resource usage, artifact hashes, and exact comparison results. Update runbook
and project status. Obtain an independent Claude review before committing/pushing.

## Review history

Narval job `13000734` completed `0:0` in 348 seconds. All 21 tests passed.
Both workers passed: 16 reference updates and eight repeated updates after a
fresh-process resume from update 8. Continuation losses/gradients, all final
parameter fingerprints, AdamW state, RNG state, and counters matched exactly.
All 477 frozen tensors and the source checkpoint stayed unchanged. Local tests
passed with four runtime-dependent skips. Claude independently reviewed the
Codex implementation and final evidence: no blockers, ready to commit; zero
review-driven fixes. Review: `artifacts/sft-runtime-review.json`.

## Acceptance

- [x] Local tests/dry-run and Narval tests pass.
- [x] Sixteen training updates produce persistent resumable checkpoints.
- [x] A fresh process exactly reproduces updates 9–16 and the final state.
- [x] Frozen parameters and original assets remain unchanged.
- [x] Evidence and limits documented; independent review passes.
