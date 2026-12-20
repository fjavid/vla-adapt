# VLA reinforcement-learning research: implementation plan

**Project owner:** Farhad  
**Purpose:** An implementation specification for a coding agent, plus a research roadmap and portfolio deliverables.  
**Research and software snapshot:** November 29, 2026.  
**Status:** Proposed work. No experiments, performance results, or hardware requirements have been established for this project.

## 1. Project brief

Build a simulation platform for studying how reinforcement learning can improve a pretrained vision-language-action model while preserving its useful skills and instruction sensitivity.

The central research question is:

> Can a compact representation of recent observations and action consequences make a frozen VLA easier to adapt to unfamiliar robot dynamics, and can we identify when its learned corrections should be trusted?

Use **RLinf, a compatible π0.5 checkpoint, and ManiSkill** as the initial stack. Start with the existing peg-insertion route. Reuse working distributed training, model loading, and simulator integration instead of rebuilding them. Implement new representations, wrappers, diagnostics, and experiment controls in a small project package.

This plan assumes that the constraint is **no physical robot experiments** and that GPU-based simulation is available. All training interaction and demonstrations below occur in simulation. GPU count and memory are unknown; measure feasibility before selecting run sizes.

### Scope and priorities

Implement all six workstreams as separable experiment families. Run the first three milestones before large comparisons.

| ID | Workstream | Main question | Main artifact |
|---|---|---|---|
| W1 | RLT/FlexRLT baseline | Can a small policy improve a frozen VLA on insertion? | Reproducible baseline, learning curves, paired videos |
| W2 | History and action-effect representations | Does learning action consequences improve adaptation to hidden friction and command delay? | Controlled representation ablation |
| W3 | Instruction sensitivity and retention | Does physical improvement preserve the requested target and previously learned tasks? | Paired-instruction benchmark and retention matrix |
| W4 | Reactive manipulation | Can a small, fast policy respond to disturbances while VLA inference is delayed? | Latency benchmark and dynamic demonstration |
| W5 | Where RL intervenes | How do LoRA, an RLT policy, and DSRL compare in data, compute, and performance? | Matched comparison and efficiency plots |
| W6 | Critic reliability | Does predicted correction advantage agree with measured returns, and can that improve intervention decisions? | Critic diagnostics and an optional calibrated gate |

**Recommended first research study:** W2 with W6 diagnostics. W1 supplies the infrastructure. W3–W5 provide additional studies and demonstrations; they should not all become simultaneous dependencies of the first result.

**Minimum useful project:** A reproducible W1 baseline, a credible W2 ablation, and W6 diagnostic plots. Completing the broader project means implementing the remaining experiment families and reporting their outcomes, including negative results.

### Instructions to the coding agent

1. Treat this document as the specification; distinguish upstream functionality from proposed additions.
2. Work milestone by milestone. Produce working code and evidence for each acceptance gate.
3. Inspect actual code at a pinned commit before using configuration keys or importing an API.
4. Keep changes to RLinf small and documented. Put experiment logic in this project's package where practical.
5. Run unit checks and bounded smoke runs during development. Every training command must have an explicit interaction and runtime budget.
6. Never silently substitute a different robot, action convention, checkpoint, observation stream, or reward.
7. Label runs as reproduction, controlled comparison, or complete-recipe comparison.
8. Record failures and incomplete integrations. A placeholder, mock policy, or untrained head does not count as a successful VLA experiment.
9. Do not interpret this plan as authorization to publish results, launch unbounded sweeps, or operate physical hardware.

## 2. Starting point and verified integration constraints

### 2.1 What the existing methods provide

- **RLinf-VLA** supplies infrastructure and VLA RL recipes. Its reported OpenVLA-OFT PPO/GRPO configurations use LoRA; that does not imply that every VLA or task uses the same update mask. Use the paper for context and inspect the chosen configuration for implementation. [S1]
- **RL Token (RLT)** learns a compact readout from VLA features and then trains a small actor–critic while the representation is frozen. The original experiments used π0.6; an RLinf π0.5 simulation implementation is a reproduction route with different ingredients. [S2, S3]
- **FlexRLT** makes feature extraction, heads, and update rules more interchangeable. The advertised STEAM example adds routing and extra models; it is a complete recipe, not a bare pooling-versus-token ablation. [S5, S6]
- **DSRL** learns a policy over a generative policy's noise input while keeping the action generator frozen. Its action variable is latent noise, not an additive motor correction. [S9, S10]
- **Real-Time EXPO-FT** is a relevant reference for delayed action generation and fast editing. Its full training recipe includes additional components and base-policy updates; a frozen-head simulation variant must be named as an adaptation of the idea. [S12, S13]

### 2.2 Initial task contract

Use this as the first compatibility target, following the RLinf insertion route:

| Item | Initial choice |
|---|---|
| Simulator task | `PegInsertionSideWideClearance-v1` |
| Robot/controller | Panda, `pd_joint_delta_pos` |
| Policy sensor inputs | Main RGB, wrist RGB, joint proprioception, instruction |
| Environment action dimension | 8 |
| Initial proprioception contract | 9 joint-position values, with exact preprocessing verified |
| Initial actor execution chunk | 10 low-level control steps |
| Initial language task | Fixed insertion instruction |
| Dataset starting point | `RLinf/rlt-maniskill-PegInsertionSide-v1-400-succ` |
| OpenPI data configuration | `pi05_rlt_maniskill_joint` |

These choices are documented in RLinf's insertion example. A generic 7D end-effector checkpoint cannot be substituted without a validated adapter and compatible training. Network prediction horizon and executed chunk length are distinct. [S4]

### 2.3 Upstream files to inspect

Paths below are **existing upstream entry points to inspect**, not the proposed project package:

| Purpose | RLinf path |
|---|---|
| Insertion Stage 1 | `examples/sft/config/maniskill_rlt_stage1_sft_openpi_pi05.yaml` |
| Insertion RLT actor–critic | `examples/embodiment/config/maniskill_rlt_stage2_ac_mlp.yaml` |
| Insertion TD3 head | `examples/embodiment/config/maniskill_rlt_stage2_td3_mlp.yaml` |
| Demonstration collection | `toolkits/lerobot/collect_maniskill_peg_lerobot_joint.py` |
| Normalization | `toolkits/lerobot/calculate_norm_stats.py` |
| FlexRLT + STEAM recipe | `examples/embodiment/config/maniskill_prefix_stage2_td3_mlp_steam.yaml` |
| π0.5 PPO integration template | `examples/embodiment/config/maniskill_ppo_openpi_pi05.yaml` |
| π0 DSRL example | `examples/embodiment/config/libero_spatial_dsrl_openpi.yaml` |
| π0.5 DSRL example | `examples/embodiment/config/libero_spatial_dsrl_openpi_pi05.yaml` |

Important source-audit findings:

- Current TD3 source uses `rollout.prefix_feature_model`. Some RLT prose still describes `rollout.rlt_feature_model`. Resolve this against the pinned file; do not mix schemas.
- The current TD3 insertion configuration enables training expert takeover. Explicitly disable it for the unassisted comparison, and verify runtime takeover counters.
- Preserve the full Stage-1 wrapper checkpoint when loading learned tokens. A bare VLA weight file can omit the token module. Share the exact normalization file across preparation and rollout.
- Current source includes π0.5 DSRL for LIBERO, although the DSRL guide centers π0. Porting that route to Panda joint-control insertion remains work.
- The general π0.5 ManiSkill PPO template uses another task/robot configuration. It is a software template, not an insertion checkpoint.
- Configuration labels alone do not establish terminal/time-limit behavior. Validate the transition-replay target in the chosen source path. [S4, S7, S8, S11]

The current prefix adapter returns reference chunks after its output transform, in environment action units, while its ManiSkill proprioception comes from transformed state. Do not normalize either twice. The current learner derives its discount exponent from reward-vector length; interrupted chunks require a per-sample duration/mask implementation. Inspect actual sampled reward shapes before assuming a replay row spans ten control ticks. [S7]

The source audit observed RLinf commit `c663d6f32ecc251ce5c16ca7b09a86a5544bdbdf`. Verify that commit with Git before adopting it; otherwise record the actual checked-out commit and update `docs/upstream_audit.md`. Do not depend on a moving `main` branch during experiments.

## 3. Hypotheses and interpretation

The following are proposed hypotheses, not established facts.

| ID | Hypothesis | Required comparison | What would weaken the hypothesis? |
|---|---|---|---|
| H1 | A compact RL head improves insertion within a fixed interaction budget. | Frozen VLA versus pooled-feature and learned-token heads | No repeatable improvement, or gains depend on privileged takeovers |
| H2 | History plus action-effect prediction improves hidden-dynamics generalization. | Reconstruction-only, matched history-only, prediction without history, and combined method | A plain history model matches it; extra capacity or data explains the gain |
| H3 | Physical adaptation can retain instruction-conditioned behavior. | Same scenes with different valid instructions; before/after RL | No initial degradation exists, or a proposed fix improves success but not command selection |
| H4 | Fresh sensory input and fast editing improve delayed control. | Same delays and sensors; fixed chunks, simple refresh, reactive head | Improvement comes only from extra observations or extra VLA calls |
| H5 | Adaptation interfaces have different performance–resource trade-offs. | Common initial backbone, tasks, data, and evaluation | Differences disappear within uncertainty or reverse under fair accounting |
| H6 | A correction gate based on measured critic reliability improves outcomes. | Tuned constant anchoring, simple gate, calibrated gate | Predicted advantage is unreliable or the gain disappears at matched intervention rate |

Before the final test, write a short preregistration in `experiments/claims.yaml`: primary metric, comparison, held-out conditions, training budget, checkpoint selection rule, and minimum useful effect. Set the effect threshold from pilot variability and project costs, not from test outcomes.

A successful software demonstration does not establish a new research contribution. Before writing a paper, compare the precise claim with RLT, FlexRLT/STEAM, DSRL, Real-Time EXPO-FT, and recent recurrent/belief-state VLA work. Recurrent state, residual actions, or noise steering alone should not be claimed as novel. [S2, S5, S9, S12, S15]

## 4. Milestones and dependency order

| Milestone | Implement | Exit gate |
|---|---|---|
| M0: feasibility and provenance | Hardware inspection, pinned dependencies, model/data manifests, simulator and model smoke checks | One real checkpoint loads; observations/actions match; a bounded rollout runs |
| M1: common foundation | Task adapter, reward/termination contract, datasets, splits, logging, evaluation | Frozen VLA evaluation and replay validation are reproducible |
| M2: baseline | Common SFT checkpoint, pooling, token reconstruction, small TD3-style policy | At least one genuine learning run; no hidden takeover; learning and evaluation artifacts saved |
| M3: hidden dynamics | Friction/delay wrappers, history module, predictive objective, matched ablations | Perturbations are observable through consequences; all four representation conditions run |
| M4: critic diagnostics | State bank, restore tests, return estimation, value/advantage analysis | Critic predictions compared with matching own-policy returns |
| M5: language and retention | Balanced multi-instruction task/data, paired evaluation, retention option | Initial policy follows commands; post-RL comparisons use the same scenes |
| M6: adaptation interfaces | LoRA/PPO adapter, DSRL insertion adapter, resource accounting | Same-checkpoint comparison passes action/noise/log-probability checks |
| M7: dynamic control | Logical timing simulator, fast observation path, reactive head and chunk baselines | Tests establish causality, action ownership, and valid replay under delay |
| M8: final study and showcase | Selected multi-seed runs, report generation, paired videos, reproducibility bundle | Claims trace to raw logs and fixed evaluation manifests |

M3 and M4 form the first research study after M2. M5 and M6 can be developed independently once M1 is stable. M7 depends on the timing and replay contracts, not on a successful DSRL port.

For each milestone, write `reports/Mx_status.md` containing: implemented changes, exact commands, tests, observed results, outstanding problems, and the next executable step. Maintain a machine-readable task checklist as well.

## 5. Proposed repository layout

Everything in this section is **new project code to implement**. Names are a suggested stable interface, not existing RLinf APIs.

```text
vla-adaptation/
  pyproject.toml
  README.md
  upstream.lock.yaml
  configs/
    profiles/{smoke,pilot,study}.yaml
    tasks/{insertion,hidden_dynamics,instructions,dynamic}.yaml
    methods/{frozen,pool_td3,rlt_td3,history_td3,predictive_td3,lora_ppo,dsrl}.yaml
    experiments/{baseline,h1_pilot,language,interfaces,reactive}.yaml
  src/vla_adapt/
    cli.py
    contracts.py
    integrations/{rlinf,openpi,maniskill}.py
    envs/{insertion,instruction_tasks,wrappers,timing,snapshots}.py
    data/{manifests,demonstrations,feature_cache,replay}.py
    representations/{pooling,rlt,history,prediction}.py
    policies/{frozen,rlt_head,lora,dsrl,reactive,gates}.py
    training/{prepare,representation,head,upstream_launcher}.py
    evaluation/{rollouts,critic_mc,instructions,retention,metrics,statistics}.py
    reporting/{plots,tables,videos,report}.py
  tests/{unit,integration,gpu}/
  experiments/{splits,claims.yaml,run_registry.jsonl}
  docs/{upstream_audit,action_contract,reward_contract,experiment_protocol}.md
  reports/
  artifacts/                 # ignored by Git except small manifests
```

Use typed configuration validation, explicit dimensions, and fail-fast checks. Prefer the repository's existing configuration system over adding a second framework unless a translation layer is necessary. A proposed CLI should resolve a project configuration into a versioned upstream launch configuration and save both.

### 5.1 Required interfaces

Implement adapters with these responsibilities:

| Interface | Required behavior |
|---|---|
| `EnvironmentAdapter` | Reset from a manifest entry, step one control tick, expose public observations, report termination, optionally snapshot |
| `VLAAdapter` | Extract masked image/language features, generate a reference action chunk, expose preprocessing metadata; optionally decode supplied noise |
| `Representation` | Build a causal compact state from current features or bounded history; declare trainable parameters and version |
| `PolicyAdapter` | Produce an action decision, reset per-environment state, serialize state, report inference cost |
| `ReplayWriter` | Store typed transitions and action provenance; verify feature/action/reward contract hashes |
| `Evaluator` | Run a frozen composed policy on a fixed manifest and write per-episode records |
| `BudgetManager` | Enforce interaction, update, wall-time, and storage limits; checkpoint on a clean stop |

For the feature adapter, map the current FlexRLT `PrefixFeatureModel.extract_prefix_obs` route to the project contract after inspecting its exact signature. Upstream exposes `z_rl`, `proprio`, and `ref_chunk`; optional additional outputs should be introduced without breaking the existing worker interface. [S6]

Add a separate token-sequence readout for the full `F_t` used in pooling and representation training. It must expose modality boundaries, token ordering, masks, and selected layer. The compact prefix-observation interface does not already provide that sequence. Keep large training-only token tensors out of ordinary actor replay unless explicitly required.

Audit optimizer ownership for any shared encoder: assign every trainable parameter to a documented optimizer or explicitly shared update rule. Upstream parameter-name routing must not accidentally put a new history module in an unintended optimizer. Check for duplicate updates and missing gradients.

### 5.2 Observation and action records

A public observation contains:

- Camera tensors and validity masks.
- Instruction text/token IDs and masks.
- Proprioception with units and normalization version.
- Capture time and arrival time for each sensor stream.
- Episode ID, control-tick index, and remaining time if the task is finite-horizon.
- Only any other sensor measurements that all compared policies are allowed to receive.

Keep simulator-only metadata in a separate structure: friction, mass, object pose labels, true queue state, success state, and disturbance schedule. It may support supervision, diagnostics, rewards, or an explicitly labeled oracle. It must not silently enter ordinary policy inputs.

An action decision records:

- Policy proposal in model coordinates.
- Reference action chunk and its generation seed, where applicable.
- Selected command after routing and common limits, in environment coordinates.
- Actual applied commands, recorded by the simulator.
- Optional latent-noise action for DSRL.
- Action owner, gate result, intended length, actual duration, and timestamps.
- Chunk ID, per-tick issued trace, consumed-prefix length, canceled suffix, and resolved controller targets.
- Policy, feature, normalization, and controller versions.

**Delayed-control distinction:** the causal RL action is the accepted command issued at the decision time. Under actuation delay, the motor command applied now may have been issued earlier. Log both. Do not train a delayed-action critic by replacing its current issued action with an unrelated command emerging from the queue.

When a gate overrides a proposed action, record the selected command, not the rejected proposal, as the action that caused the transition. For a latent-action learner, an externally substituted motor action cannot automatically be labeled with the rejected noise sample.

## 6. Common task, data, and checkpoint preparation

### 6.1 Establish one action contract

Write `docs/action_contract.md` and a serialized manifest that specifies:

1. Robot, controller mode, control frequency, physics frequency, and action bounds.
2. Ordering and units of each action/proprioception dimension.
3. Gripper convention and whether joint commands are deltas, targets, or velocities.
4. Image sizes, cropping, channel order, and preprocessing.
5. VLA internal padded action dimension versus the actual 8D environment action.
6. Native prediction horizon `P`, scheduled execution horizon `C`, and actual elapsed ticks `n`.
7. Normalization statistics, their digest, and where they were fitted.
8. Whether clipping occurs before or after denormalization.

Test normalization round trips, gripper sign, known positive joint deltas, and equivalence of a reference chunk executed through the adapter and through the original route. Use the controller's actual supported bounds; do not invent limits from a generic robot example.

### 6.2 Common preparation versus original-recipe reproduction

Maintain two separate experiment tracks:

- **Controlled-components track:** prepare one task-compatible SFT backbone, freeze it, then train alternative representations on the same data. LoRA, head RL, and DSRL all start from this same backbone.
- **Complete-recipes track:** run a method's intended preparation and additional components, recording its extra data and compute.

For the controlled track:

1. Obtain compatible demonstrations, split them by whole episode, and validate the action contract.
2. Fit preprocessing statistics on training data only.
3. Train or validate a common task-compatible π0.5 SFT checkpoint.
4. Save a `backbone_manifest.json` identifying weights, data, transforms, and validation performance.
5. Train pooling projections, learned tokens, and predictive/history modules with that backbone frozen.
6. Initialize all online comparison methods from the same selected backbone and declared preparation data.

Distinguish the converted initial `pi05_base` asset from a task-trained full Stage-1 actor directory. Record each asset's intended loader and stage; they are not interchangeable checkpoint formats.

A joint SFT-plus-token reproduction may change backbone weights. If used, extract that resulting backbone as the common starting point for every controlled comparison or keep the run in the complete-recipes track.

### 6.3 Data to retain

Keep two datasets:

- `D_sft`: successful demonstrations for task preparation.
- `D_repr`: a common representation-learning dataset containing successful and unsuccessful behavior under the declared training dynamics.

Collect `D_repr` with a frozen, versioned behavior policy and bounded exploration. Record the collection cost for every method that uses it. Reconstruction and prediction variants must see the same episodes and observations; only their objectives differ.

Store raw observations or a recoverable reference to them, issued and applied commands, rewards, terminal flags, timestamps, and simulator labels separately. Split before creating overlapping history windows. Never randomly split windows from the same episode across training and validation.

Do not use test rollouts to fit normalization, select checkpoints, collect representation data, or tune a gate.

## 7. W1: implement the baseline

### 7.1 Frozen VLA and pooled features

First run the SFT VLA alone on a fixed validation manifest. Record success, return, duration, action bounds, and inference costs.

Implement a simple feature baseline:

1. Extract image and language prefix tokens from the same frozen backbone.
2. Mask padding before pooling.
3. Pool each modality separately and concatenate with normalized proprioception.
4. Use a small projection to the same representation dimension as the comparison model.
5. Document image-only and image-plus-language variants; use image-plus-language for W3.

When pooled width already matches the selected representation width, use an identity projection. Otherwise train a linear bottleneck with the common reconstruction objective on `D_repr`, then freeze it. Count this preparation cost. Do not weaken pooling with an unexplained frozen random projection; retain a native-width pooling baseline as a useful sensitivity check.

If baseline success is effectively zero, check checkpoint/controller/preprocessing compatibility and improve common task preparation before attempting extensive RL. If it is near the ceiling, use a predeclared harder training/validation condition to create headroom; leave test conditions untouched.

### 7.2 Learned RL token

Use separate notation for VLA embeddings and the RL token:

\[
F_t = f_{\mathrm{VLA}}(o_t,\ell),\qquad
z_t = E_\phi(F_t).
\]

Here `F_t` is the embedding sequence, and `z_t` is the compact RL representation. A decoder reconstructs the embeddings from that representation:

\[
\widehat F_{t,i}
  = D_\psi(z_t,\operatorname{sg}(F_{t,<i})),
\qquad
L_{\mathrm{rec}}
  = \frac{\sum_i m_i\|\widehat F_{t,i}
      -\operatorname{sg}(F_{t,i})\|^2}
         {\sum_i m_i}.
\]

`sg` means stop-gradient; `m_i` masks valid tokens. This describes an autoregressive, teacher-forced reconstruction objective. Check the pinned implementation's masking and decoder conditioning against the paper. In the controlled track, only `E_phi` and `D_psi` are updated here. Freeze the learned encoder before online RL. The decoder is unnecessary for policy deployment. [S2]

Detach the VLA features before the readout encoder as well as on decoder targets. Stopping only target gradients is insufficient if an unfrozen VLA also feeds the encoder. For the decoder causality test, hold the readout fixed and perturb teacher-forced tokens at/after the predicted position.

For the initial reproduction, retain the upstream token dimension and architecture. For a compact-dimension ablation, compare selected dimensions such as 256, 512, and the upstream size, with matched downstream heads. These are experiment choices, not paper defaults.

### 7.3 Small actor and twin critics

Use the working upstream RLT/TD3 head as the starting point. For the controlled representation comparison, keep one update rule and one actor/critic architecture across feature variants.

A proposed controlled objective is:

\[
a_t = \mu_\theta(x_t,A_t^{\mathrm{ref}})+\epsilon_t,
\]

\[
L_{\mathrm{actor}}
 = \mathbb E\!\left[
  -Q_1(x_t,\mu_\theta(x_t,A_t^{\mathrm{ref}}))
  +\beta\,\operatorname{MSE}_{\mathrm{valid}}
       (\mu_\theta(x_t,A_t^{\mathrm{ref}}),A_t^{\mathrm{ref}})
 \right].
\]

`x_t` is the declared representation, proprioception, and public timing/context needed by that variant. The actor outputs a **complete action chunk**. An additive residual is a separate ablation.

Implementation requirements:

- Initialize the actor by fitting reference actions on training data, or use the upstream validated warmup. Record which.
- Use twin critics, target networks, delayed actor updates, and target-action smoothing consistently.
- Normalize the anchor loss over valid action dimensions and steps.
- Log Q magnitude, anchor loss, action magnitude, target values, clipping fraction, and gradient norms.
- Apply reference-input dropout only as a declared option. The anchor target remains the actual reference action even if its actor input is dropped.
- Keep reference generation settings fixed across the comparison.
- Confirm that the VLA and frozen representation receive no parameter updates.
- Start with a fixed validated anchoring coefficient; adapt it only in a separately labeled experiment.
- Disable automatic expert rescue for the main unassisted study.

The original RLT route is an anchored off-policy actor–critic rather than standard entropy-maximizing SAC. DSRL may use a different algorithm; do not conflate their objectives. [S3, S9]

### 7.4 Phase switching

For the upstream reproduction, preserve and document its phase switch. Report if the switch uses simulator-only task information.

For the controlled study, prefer an actor controlling the full episode after warmup. If reliable learning requires a handoff, use the same public-observation or fixed-time handoff for all methods, and include handoff state in the policy context.

Do not let one method obtain an expert's actions or a privileged phase signal while another receives neither. Keep intervention-assisted runs as separate results.

Audit transition recording as well as routing. The ManiSkill prefix replay path filters rows using `forward_inputs.record_transition`. Map the proposed `full_episode` option to verified upstream routing/recording behavior, and assert that recorded transitions cover the intended decisions. Disabling a gate must not silently remove pre-contact data or all replay. [S7]

## 8. Replay, chunk discounting, and terminal semantics

These are correctness requirements for every experiment family.

### 8.1 Transition schema

Store at least:

```python
@dataclass
class Transition:
    episode_id: str
    decision_id: int
    obs_ref: str
    next_obs_ref: str
    public_history_ref: str
    issued_action: Tensor
    applied_action_trace: Tensor
    reference_action: Tensor | None
    next_reference_action: Tensor | None
    reference_generation_metadata: dict
    latent_action: Tensor | None
    rewards_per_tick: Tensor
    elapsed_ticks: int
    terminated: bool
    truncated: bool
    horizon_exhausted: bool
    bootstrap_allowed: bool
    action_owner: str
    policy_version: str
    feature_version: str
    contract_hash: str
```

This is a schema sketch; add masks, timestamps, and serialized-state references from Section 5. Store terminal observations before vectorized automatic reset. Never use the next episode's reset observation as the old episode's bootstrap state.

Define a reference-generation rule for the target actor. Either cache the next reference and its model/sampling version, or regenerate it from the correct next observation with the declared sampling distribution. Never supply the current reference as the next reference. If the critic conditions on reference features, include them consistently in both current and next critic inputs; record this architectural choice.

### 8.2 Correct multi-step target

Define discounting at a **low-level control tick**. If a decision spans `n` actual ticks:

\[
R_t^{(n)}
 = \sum_{j=0}^{n-1}\gamma^j r_{t+j+1},
\qquad
y_t=R_t^{(n)}
   +b_t\gamma^n\min_{i=1,2}
      Q_{\bar\omega_i}(x_{t+n},\widetilde a_{t+n}).
\]

`b_t` is the explicit bootstrap mask. Use actual duration when a chunk is interrupted or terminates early. When changing chunk length, keep the same per-tick discount. If control frequency itself changes, specify discount per unit physical time and convert it consistently.

Use these distinct cases:

| End condition | Bootstrap rule |
|---|---|
| Success/failure that ends the task | No bootstrap |
| Finite task deadline that defines failure | No bootstrap; remaining time is part of the task context |
| Artificial collection cutoff in an otherwise continuing task | Bootstrap from the true final observation |
| Vectorized reset | Preserve the preceding case; reset observation is never a substitute |

The project default should be a finite-duration task: success, terminal failure, or deadline ends the return. Short learner rollout batches are only collection cutoffs. Document any reproduction that instead uses a continuing objective.

Unit-test the actual learner target, not just a standalone helper. The RLinf transition route may use different flags from the high-level configuration.

### 8.3 Replay and frozen features

Feature caching is valid only when the feature extractor and preprocessing remain fixed.

- Include backbone, token encoder, tokenizer, normalization, and history-definition hashes in the cache key.
- If a representation changes, invalidate its cached latents or re-encode source records.
- For a trainable recurrent adapter, store sequences of frozen per-step features and recompute the adapter with burn-in and episode masks.
- Do not treat hidden states produced by old recurrent weights as current states.
- Save replay sampling state, optimizer/target state, RNGs, and schedules for resumable runs.

When gates select between policies, train continuation targets for the actual declared composed policy. A critic for an always-active head is not automatically a critic for a gated mixture.

When edits occur at each tick, use tick-level transitions for the edit policy. Do not attribute rewards from a later edited trajectory to a stale, unexecuted macro-action.

An interruption closes a macro-transition at the new decision boundary. Preserve already queued actuator commands in the endpoint state; do not clear them just to simplify bootstrapping. Track which proposed suffix was canceled and which commands remain committed.

## 9. W2: hidden dynamics and action-effect representations

### 9.1 Build a controlled hidden-dynamics benchmark

Implement task wrappers for two initial factors:

1. **Contact friction:** vary the relevant peg/socket contact materials, with parameters fixed during an episode.
2. **Actuation delay:** queue issued commands for a fixed number of control ticks before applying them.

Start with one factor at a time, then test their combinations. Do not introduce mass, camera shift, sensor delay, and moving targets simultaneously.

A proposed initial split is:

| Factor | Training | Validation | Held-out tests |
|---|---|---|---|
| Friction multiplier relative to nominal | 0.8, 1.0, 1.2 | Same values, new scenes | 0.6 and 1.4; separately label extrapolation |
| Command delay, control ticks | 0 and 1 | 0 and 1, new scenes | 2 and 3 |
| Joint combinations | Declared subset | Disjoint scenes from that subset | Unseen combinations, separately from new factor levels |

These values are starting candidates. Use pilots to check solvability and physical plausibility, then freeze the split before final experiments. Record actual material coefficients, not just multipliers. Simulator contact-material combination rules may make the effective friction different from a naive product.

Implementation details:

- Use supported material construction/update APIs at reset. If the physics backend requires scene reconstruction, implement that explicitly.
- Verify that each parameter changes physical behavior under the same action sequence.
- Keep metadata hidden from policy observations and task text.
- Reset delay queues per environment, including partial resets in a vectorized environment.
- Define startup commands explicitly, for example a controller-validated hold command.
- Specify what is delayed: by default queue the controller input delta and interpret it when applied. Audit whether the controller resolves deltas relative to current state or previous target, and log the resolved target. Delaying an absolute target computed at issue time is a different experiment.
- Do not expose the true actuator queue or delivery time to a policy studying *hidden* actuation delay.
- Give the policy its own issued-command history and available measured proprioception.
- Log actual applied commands privately for debugging and causal checks.
- Reserve an oracle with physics parameters as a diagnostic upper-bound candidate, not an ordinary baseline.

A representation cannot infer dynamics that never affect its observations. Include a diagnostic showing that the perturbations alter motion/contact outcomes and that recent public history contains useful information.

### 9.2 Representation variants

Use a common output dimension, common actor/critic, common preparation data, and common online interaction budget.

| Variant | Inputs | Offline objective | Purpose |
|---|---|---|---|
| P0 | Current pooled VLA features | Identity or reconstruction-trained linear projection | Cheap baseline |
| R0 | Current VLA token sequence | Reconstruction | RLT-style baseline |
| H0 | Causal observation/command history | Reconstruction of current features | Isolate memory |
| P1 | Current observation, with action-conditioned prediction head | Reconstruction + prediction | Isolate prediction without memory |
| H1 | Same causal history as H0 | Reconstruction + prediction | Main proposed method |

For a strong research comparison, also include a standard recurrent actor–critic trained with sequence replay. A frozen reconstruction-only history module is not the only reasonable memory baseline.

Use a small GRU for the initial history encoder; a causal transformer is optional. Start with a history of roughly 10–20 control ticks and a compact hidden state. Tune the window on validation only. Match H0 and H1 architectures exactly; only their auxiliary objective should differ.

Add a history-masked version of the H0 architecture to isolate temporal information. R0 versus H0 changes architecture as well as history, so that pair alone cannot establish a pure memory effect.

VLA features may arrive less frequently than proprioception. Store feature timestamps and reuse the most recently available feature with an age indicator. Repeated cached features are not new observations.

### 9.3 Proposed predictive objective

Let `u_t` be the command issued at control tick `t`, and let `p_t` denote available proprioception:

\[
h_t =
H_\phi(F_{\le t}^{\mathrm{available}},
       p_{t-L+1:t},u_{t-L:t-1},
       \text{timestamps},\ell).
\]

Train a prediction head using observed training transitions:

\[
\widehat{\Delta p}_{t,k}
   = g_{\psi,k}(h_t,u_{t:t+k-1}),\qquad
\Delta p_{t,k}=p_{t+k}-p_t,
\]

\[
L_{\mathrm{pred}}
 = \sum_{k\in\mathcal K}
    w_k\,\operatorname{Huber}
       (\widehat{\Delta p}_{t,k},
        \operatorname{sg}(\Delta p_{t,k})).
\]

Use candidate horizons such as `K={1,5,10}` control ticks, masking targets past episode ends. Standardize prediction targets using training statistics.

Respect coordinate conventions when forming differences; use a wrap-aware representation for any periodic angle rather than assuming subtraction always works.

The future command sequence is available to the **offline prediction head** as a conditioning variable. It must never be added to the actor's current observation. At deployment, the policy consumes `h_t`; prediction heads may be discarded.

Future commands from a feedback policy can reveal future-state information and create a prediction shortcut. Include one-step/current-command prediction and a current-proprioception-plus-commands predictor without learned history. If necessary, collect short controlled command segments. These controls test whether low prediction loss depends on useful history.

Optional extensions:

- Predict future compact visual features, using stopped-gradient targets.
- Predict contact events or object motion as auxiliary targets.
- Use simulator object poses only as explicitly declared privileged training labels.
- Compare proprioception-only prediction against visual/contact prediction.
- Probe friction or delay from `h_t` after training to diagnose information content.

Do not claim that good parameter classification or low prediction loss proves improved control.

Use:

\[
L_{\mathrm{repr}}
 = L_{\mathrm{rec}}+\lambda_{\mathrm{pred}}L_{\mathrm{pred}}.
\]

First train the representation offline and freeze it for online RL. Online joint representation/RL updates are an additional experiment requiring sequence replay, versioning, and target-encoder decisions.

### 9.4 Required ablations and outputs

Before a research claim, compare:

- History-masked H0 versus H0: benefit from temporal information; also report R0 versus H0.
- R0 versus P1: benefit from prediction without history.
- H0 versus H1: benefit from prediction with matched history capacity.
- H1 versus a standard recurrent RL baseline.
- H1 versus a retrained no-command-history model; use shuffled history as a supplementary stress test.
- Familiar conditions versus held-out combinations and extrapolated parameters.

The shuffled-history diagnostic should preserve tensor sizes and marginal distributions. A drop shows sensitivity to observation–command relationships; it does not by itself prove causal dynamics inference.

Outputs:

1. Success versus simulator interactions.
2. Performance by friction/delay condition.
3. Adaptation over elapsed episode time.
4. Prediction error by condition, paired with control outcomes.
5. Representation and inference cost.
6. Failure taxonomy: wrong approach, unstable contact, failed alignment, delayed response, timeout.

Useful negative result: ordinary history performs equally well. Report that outcome rather than adding objectives until a test advantage appears.

## 10. W6: critic reliability and correction decisions

Implement this early because it can explain W2 failures.

### 10.1 Define the value being checked

For a frozen composed policy `pi`, the reward-only action value is:

\[
Q^\pi(h,a)
 = \mathbb E_\pi\left[
   \sum_{j=0}^{T-t-1}\gamma^j r_{t+j+1}
   \mid h_t=h,\ a_t=a
 \right].
\]

The continuation policy includes reference generation, phase routing, dropout/noise at deployment, reactive logic, and fallback behavior. Record its complete configuration.

A discounted critic is not generally a success probability. Even with one reward of one at success, it estimates discounted success:

\[
Q^\pi(h,a)
 = \mathbb E_\pi[
    \gamma^{\tau-1}\mathbf 1_{\mathrm{success}}
   \mid h,a].
\]

If the learner uses entropy bonuses, reward shaping, or a different horizon, either reproduce that target in the diagnostic or train a separate reward-only evaluation critic. Keep PPO's state-value critic, DSRL's latent-action critic, and an RLT motor-action critic separate.

### 10.2 Build an evaluation state bank

Collect a held-out bank of decision points covering approach, contact, difficult alignment, recovery, and failure-prone situations. Avoid selecting only successful trajectories.

Each entry needs:

- Full simulator state and physical parameters.
- Environment RNG and wrapper state.
- Controller state, command queues, sensor buffers, and time.
- Policy recurrent history and any pending proposal.
- Episode deadline and reference-generation context.
- Public observation/history actually visible at that decision.

Implement a restore-and-replay test: restore the same entry twice, replay identical commands, and compare state, rewards, and end flags within declared tolerances. A position/velocity snapshot alone may be insufficient.

If exact restoration is unavailable, reproduce states by rerunning from a reset seed and recorded prefix. If that also fails, label branching as approximate and use trajectory-level return diagnostics; do not claim exact counterfactual evaluation.

### 10.3 Monte Carlo evaluation

For each selected state/history and candidate command:

1. Restore the saved state.
2. Execute the candidate first action or chunk.
3. Continue with the same frozen deployed policy.
4. Record the matching discounted return.
5. Repeat with independent continuation randomness when such randomness exists.

\[
\widehat Q_{\mathrm{MC}}(h,a)
 = \frac1M\sum_{m=1}^M G^{(m)}.
\]

Start with a small state bank and a few continuations; expand where variance makes conclusions uncertain. Deterministic policy plus deterministic simulation gives repeated identical returns, not independent uncertainty estimates.

For action-ranking checks, compare a reference action, the learned correction, and a small predeclared candidate set. Use paired continuation seeds to reduce variance while preserving the correct marginal continuation policy.

For correction advantage:

\[
\widehat A_{\mathrm{corr}}
 = \widehat Q(h,a_{\mathrm{corr}})
   -\widehat Q(h,a_{\mathrm{ref}}).
\]

Both branches must use the same declared continuation policy. Changing the deployed gate changes that policy and requires fresh calibration.

Under partial observability, a critic predicts an average conditional on its public history. A fully specified hidden simulator state is only one member of that conditional distribution. Report aggregate and condition-stratified errors; do not diagnose every state-specific deviation as overestimation.

### 10.4 Metrics and optional gate

Report:

- Return RMSE/MAE and signed bias.
- Predicted-return bins versus empirical mean return.
- Action ranking and sign accuracy of correction advantage.
- Errors by hidden dynamics and observation age.
- Twin-critic disagreement versus actual error.
- Return and success at matched intervention rates.

Twin critics are not automatically a calibrated uncertainty estimator. If adding an ensemble, specify how its data, initialization, and targets differ; validate its uncertainty empirically.

Only after diagnostics work, implement an optional gate:

1. Fit a small calibration model on a calibration split, separate from test.
2. Estimate whether correction advantage is positive.
3. Select a threshold on validation under a declared intervention budget.
4. Compare with a tuned constant anchor, a simple threshold gate, and any established routing baseline used.
5. Re-evaluate calibration under the resulting composed policy.

Make that last step an acceptance gate: collect fresh diagnostics under the selected gate/head/base mixture. Counterfactual branches preserve existing delay queues and pending controller state.

A conservative score such as `mean predicted advantage - k * ensemble spread` is a heuristic until calibrated. Do not describe it as a mathematical confidence bound without supporting assumptions.

If predicting success probability separately, use Brier score/log loss and probability reliability plots. Do not apply probability calibration metrics directly to an arbitrary Q-value.

## 11. W3: instruction sensitivity and skill retention

The single-instruction insertion example cannot answer this question. Build a small multi-instruction suite with demonstrated initial instruction following.

### 11.1 Task and data implementation

Start with two visually distinguishable objects and one target receptacle, for example red/blue pegs. Keep robot, controller, cameras, and action convention unchanged.

1. Randomize positions independently of color and instruction.
2. Balance target frequencies.
3. Create paired scene IDs with alternative valid commands.
4. Define success from the instructed target's state.
5. Record wrong-target grasp/manipulation separately from failure to finish.
6. Collect successful demonstrations for all training commands.
7. Prepare one common multi-instruction SFT checkpoint before RL comparisons.

If two-peg insertion is too difficult to prepare reliably, first implement a two-object pick-and-place version with the same controller. Keep it as a separate task family and establish its own common checkpoint. Do not call cross-task checkpoint differences a controlled adaptation comparison.

Hold out separately:

- New wording for familiar commands.
- New object-position/command combinations.
- New task combinations, only when supported by preparation data.

Do not manufacture “language understanding” from a fixed prompt or a color-position correlation.

### 11.2 Evaluation

For each scene, evaluate commands for both valid targets using paired seeds. Report:

- Instruction-conditioned success.
- Wrong-target manipulation.
- Pair success: both commands handled correctly in their corresponding runs.
- Behavior change when the command changes.
- Nominal physical success independent of command correctness, clearly separated.

A policy that switches actions with language but fails both tasks is not instruction competent. A policy that completes a manipulation while ignoring the requested object is not instruction successful.

Verify that changed text reaches the VLA preprocessing and the head's representation. Image-token selection alone does not prove language independence because those tokens can already be contextualized.

### 11.3 Retention interventions

First measure whether forgetting exists. Then compare a small number of interventions:

- Frozen backbone with language-conditioned head.
- LoRA RL with no retention term.
- LoRA RL with a small, fixed mixture of supervised demonstration replay.
- Optional distillation toward the common initial policy on retained tasks.

For a flow-based policy, use its supported supervised/flow objective for retention. Do not assume an unavailable exact action-distribution KL.

Track performance on task set A before adaptation to B and after adaptation to B. Report a retention matrix and forgetting relative to the common starting checkpoint. Count retained-task examples and compute in the budget.

A frozen backbone does not guarantee retention of the composed policy: its new head can still choose actions that ignore language or harm old skills.

## 12. W5: compare LoRA, RLT, and DSRL

### 12.1 Comparison tracks

Run two clearly labeled comparisons:

1. **Representation study:** one off-policy algorithm, one head architecture, one task/checkpoint; vary the representation.
2. **Adaptation recipe study:** LoRA/PPO, frozen-feature head RL, and DSRL; compare the complete adaptation systems under common external budgets.

The second does not isolate adaptation location from optimizer, critic, exploration, and replay differences. State that limitation in the report.

### 12.2 LoRA implementation

Use RLinf's π0.5 RL route as the integration starting point, adapting it to the common insertion checkpoint and Panda action contract.

Required steps:

1. Inspect action generation, flow-noise likelihood construction, rollout storage, and PPO loss.
2. Verify the insertion data transform and action padding/masks.
3. Add LoRA only to declared modules and add the required value head.
4. Print trainable names/counts and test nonzero gradients in intended modules.
5. Verify frozen module hashes before/after an update.
6. Test rollout log-probabilities against the learner recomputation before any PPO update.
7. Start with synchronous rollout/update, then add distributed overlap only if needed.
8. Match reward, terminal semantics, execution length, and evaluation sampling settings.

Retain the native denoising-chain/intermediate stochastic fields needed for likelihood recomputation; final motor actions alone are insufficient. The before-update probability ratio should be approximately one using matching sampler settings, stored noise state, time/action masks, and probability aggregation.

Do not use an arbitrary Gaussian density over final motor actions as the likelihood of a deterministic flow sampler. Reuse and validate the supported RL construction. [S8]

Use one declared LoRA scope initially, such as supported action-expert modules. Backbone-inclusive LoRA is a separate variant with different memory/retention implications. GRPO is optional after PPO works; if included, group rollouts from identical initial conditions and document its reward and masking conventions.

### 12.3 DSRL implementation

Start from the existing π0.5 DSRL source and port the task contract:

\[
u_t\sim\pi_\eta(u\mid x_t),\qquad
A_t=\operatorname{Decode}_{\mathrm{VLA}}(o_t,\ell,u_t).
\]

The VLA decoder remains frozen. The critic's action is `u_t`; store both `u_t` and the resulting motor chunk.

Required steps:

1. Expose supplied-noise sampling through `VLAAdapter`.
2. Record exact noise dimension, temporal layout, distribution, squashing, and padding.
3. Verify sampler parity: same observation and noise produce the same action chunk as the native sampler.
4. Verify random-noise sampling reproduces the original base sampler distribution.
5. Port observations and normalizers to the Panda checkpoint.
6. Reuse the upstream noise-policy SAC machinery and audit entropy targets.
7. Make the motor-action transformation identical to other methods.
8. Count every VLA decode and candidate sample.

A noise vector per horizon position and one vector tiled across time define different action spaces. Do not silently interchange them. Motor demonstrations do not identify their generating latent noise; use them for common SFT, not fabricated latent-action replay labels. [S9–S11]

If this task port is blocked, retain the completed RLT/LoRA comparison and a separately labeled supported LIBERO DSRL reproduction. Do not present cross-environment results as the planned same-task comparison.

### 12.4 Resource fairness

Match common backbone, preparation data, observations, reset distributions, reward, deadlines, expert access, and test instances.

For all methods record:

- Executed simulator control ticks, including failed exploration.
- Reset count and preparation/demo collection.
- VLA calls, diffusion/flow steps, and candidate count.
- Optimizer updates, minibatches, and replay reuse.
- GPU-hours, wall time, peak memory, and inference latency.
- Total and trainable parameters.

Use equal-interaction learning curves as the primary data-efficiency result. Also report equal-wall-time performance when feasible. Equal update counts or trainable parameter counts alone are not equal resource budgets.

## 13. W4: delayed and reactive manipulation

### 13.1 Start with timing, then add motion

First validate delayed execution on the existing static task. Then introduce a controlled disturbance, such as a socket displacement before contact or a moving object in a prepared pick task.

The initial policy must be competent in the undisturbed task. If a new dynamic task needs demonstrations/SFT, prepare a common starting policy and account for that cost.

Keep three mechanisms separate:

| Mechanism | Meaning | Required state |
|---|---|---|
| Observation delay | A sensor packet arrives late | Sensor buffers and capture times |
| Inference delay | Action generation finishes after its input was observed | Pending jobs, ready times, proposal IDs |
| Actuation delay | Issued commands affect the robot later | Actuator queue and command provenance |

For hidden actuation delay, the policy does not receive the true queue. For known inference scheduling, its own pending jobs and committed commands are public controller state.

### 13.2 Two timing modes

Implement both:

- **Logical-clock mode:** delay measured in control ticks; simulator time advances deterministically while inference results remain unavailable until their scheduled ready time. Use this for controlled comparisons.
- **Measured-runtime mode:** real model inference and scheduler timing, reporting hardware, batch size, sensor preprocessing, and p50/p95 latency. Use this for systems demonstrations.

Do not simulate delay by merely sleeping while the simulated world is paused. Disturbances and command execution must advance on the task clock. Schedule disturbances in physical time, not policy-decision count.

Reuse RLinf's RTC evaluation infrastructure where compatible, but do not assume it supplies online head replay or an EXPO-FT-equivalent training objective. [S14]

### 13.3 Reactive controller

Use a slow VLA proposal plus a small controller with fresh public observations:

\[
a_t^{\mathrm{edit}}
 = \operatorname{limit}\left(
      a_t^{\mathrm{ref}}
      +\rho_\eta(
          h_t,\ p_t,\ e_{\mathrm{fast}}(I_t),
          a_t^{\mathrm{ref}},
          \text{proposal age})
   \right).
\]

`e_fast` is a small visual encoder if fresh visual reaction is claimed. Fresh proprioception alone cannot establish reaction to an unseen object displacement.

Implement variants in this order:

1. Fixed reference chunk with delayed inference.
2. Shorter fixed execution horizon, with its extra VLA compute counted.
3. Simple public-observation refresh/interruption rule.
4. Small edit policy at chunk boundaries.
5. Optional edit policy at every control tick.
6. Optional adaptive execution horizon.

Candidate execution lengths such as 2, 5, and 10 are validation choices. Native prediction horizon remains sufficient for the chosen execution and delay scheme.

For a prefix-conditioned pipeline that reserves `d` predicted steps as a committed prefix and then executes `C` new steps, require `P >= d + C`. Do not extend the model horizon by changing a configuration without validating checkpoint support. A plain delayed sampler that executes its first `C` outputs on arrival is a different baseline; do not discard its first `d` outputs as though it were prefix-conditioned.

Boundary editing and per-tick editing are different controllers. Per-tick changes can invalidate a prefix that another inference job assumed was committed. Either preserve committed prefixes or cancel/recompute the affected job and log the cost.

### 13.4 Scheduler contract

Implement:

- A command queue with explicit ownership.
- A pending proposal containing source observation, capture/ready ticks, checkpoint hash, and episode ID.
- A predeclared startup action.
- A deadline-miss fallback.
- Rejection of proposals from old episodes.
- Cancellation or invalidation on reset and incompatible edits.
- No access to an inference result before its ready tick.
- Replay of the actual causal decision and its actual duration.

A minimal logical-clock loop is:

```python
for tick in simulator_clock:
    receive_sensor_packets_available_at(tick)
    publish_inference_results_ready_at(tick)

    if should_request_proposal(tick):
        enqueue_proposal(current_public_history, ready_at=tick + delay)

    decision = controller.choose_command(
        available_observations, ready_proposals, command_context
    )
    issued = common_action_transform_and_limits(decision)
    applied = actuator_queue.accept_and_advance(issued)
    outcome = simulator.step(applied)

    log_issued_applied_and_outcome(decision, issued, applied, outcome)
    close_completed_transitions_with_actual_elapsed_ticks()

    if outcome.ends_episode:
        cancel_pending_work_and_clear_only_this_environment()
```

This is proposed logic, not an upstream API. Define whether the background pipeline supports one or several in-flight proposals; start with one.

The Real-Time EXPO-FT code is useful for prefix handling and scheduling. Its DROID integration is not a ready-made ManiSkill backend. Use a clearly labeled reduced frozen-base baseline first; implement the complete recipe only if needed for the research claim. [S12, S13]

### 13.5 Outputs

Produce:

- Success versus inference delay and disturbance magnitude.
- Control-error and contact metrics versus observation age.
- Completion-time distributions with failures retained.
- VLA calls and compute versus success.
- Deadline misses, stale proposal drops, and action discontinuities.
- Paired videos showing the same disturbance under baseline and reactive policies.

New visual access must be matched across compared fast controllers or explicitly treated as an information-access ablation.

## 14. Experimental protocol and reporting

### 14.1 Fixed manifests

Create immutable train, validation, calibration, and test manifests. Each row identifies:

- Task, reset/scene seed, and instruction.
- Physical parameter settings.
- Delay and disturbance schedules.
- Episode deadline.
- Split and condition labels.
- Dataset/checkpoint preparation lineage.

Training seeds, reset seeds, action-sampling seeds, and disturbance seeds are separate RNG streams. Use stable episode IDs for paired evaluations.

Keep test data out of tuning. If a test result motivates a new design, declare that benchmark exploratory and reserve a fresh confirmation set.

### 14.2 Manageable experiment matrix

Do not run a full product of representations, algorithms, tasks, delays, and gates.

| Stage | Initial comparison | Expand only after |
|---|---|---|
| Baseline | Frozen VLA, pooled TD3, RLT TD3 | Contracts and learning verified |
| Main representation study | R0, H0, P1, H1; add standard recurrent RL | Hidden-dynamics benchmark has a measurable challenge |
| Critic study | Reference/correction ranking for selected checkpoints | Restore and return definitions verified |
| Language study | Common initial policy, head RL, LoRA RL | Initial command following verified |
| Interface study | RLT, LoRA, DSRL | All task ports pass parity checks |
| Reactive study | Fixed chunks, shorter chunks, simple refresh, reactive head | Delay logic and fresh observation path verified |
| Combined method | Best validated representation plus calibrated gate | Components independently justify combination |

Use one training seed for debugging, three for screening, and preferably five independent training seeds for final comparisons. If the budget only supports fewer seeds, show individual outcomes and describe the evidence as exploratory.

As an initial evaluation size, use 100 paired episodes per selected condition per seed, increasing only if uncertainty remains too large for the planned claim. These are planning defaults, not a universal statistical guarantee.

### 14.3 Required metrics

Primary metric: **success within the common task deadline**.

Secondary metrics:

- Discounted reward under the shared reward contract.
- Learning-curve area over a fixed interaction range.
- Interactions to a preregistered performance level; report non-attainment.
- Completion-time distribution with failures treated as timed-out/censored outcomes.
- Completion time conditional on success, explicitly labeled.
- Wrong-target behavior and retained-task success.
- Contact/collision metrics, action discontinuity, and intervention rate.
- Compute, memory, VLA calls, and inference latency.

If contact measurement supplies impulses, convert using the correct simulation interval before labeling values as forces. State units and filtering. Task-specific violation thresholds are diagnostic engineering criteria, not certified safety limits.

Use paired comparisons across matching evaluation instances. Bootstrap with training-seed and episode/scene clustering; instruction pairs belong to the same scene cluster. Show seed-level outcomes. Do not treat thousands of episodes from one trained policy as thousands of independent training runs.

Save per-episode data so the report can be regenerated without training. Specify confidence-interval methods and estimands in the report. Do not select the best test seed or best test checkpoint.

### 14.4 Checkpoint selection

Choose a checkpoint using validation success at predeclared intervals; use a fixed tie-break such as lower validation compute or earlier step. Evaluate the selected checkpoint once on test.

Also retain fixed-budget checkpoints for learning curves. Distinguish “best validation checkpoint” from “final checkpoint.” Use the same rule for every method.

## 15. Configuration and CLI specification

The commands in this section are **interfaces for the coding agent to implement**. They are not claims that these commands exist upstream.

### 15.1 One validated project configuration

Create strict schemas for task, data, model, representation, algorithm, timing, evaluation, and budget. Unknown keys should fail.

Example pilot configuration:

```yaml
project:
  name: vla_adaptation
  experiment: hidden_dynamics_h1
  track: controlled_components
  seed: 0

assets:
  upstream_lock: upstream.lock.yaml
  backbone_manifest: artifacts/common_sft/backbone_manifest.json
  representation_manifest: artifacts/h1/representation_manifest.json
  action_contract: artifacts/contracts/action_contract.json

task:
  name: insertion
  env_id: PegInsertionSideWideClearance-v1
  controller: pd_joint_delta_pos
  action_dim: 8
  proprio_dim: 9
  control_hz: 10
  deadline_control_ticks: 300
  reward: sparse_success_once
  expert_takeover: false
  policy_phase: full_episode

representation:
  name: history_predictive
  history_control_ticks: 20
  frozen_during_rl: true
  action_history: issued_commands
  include_language: true
  include_feature_age: true

policy:
  name: rlt_td3
  execution_horizon: 10
  native_horizon_from_manifest: true
  output_mode: full_chunk
  anchor_beta: 1.0
  reference_input_dropout: 0.0

algorithm:
  gamma_per_control_tick: 0.99
  bootstrap_at_task_deadline: false
  target_smoothing: true
  actor_update_period: 2
  updates_per_new_transition: 1
  reward_scaling: none

timing:
  mode: logical_clock
  inference_delay_ticks: 0
  actuation_delay_from_manifest: true

evaluation:
  validation_manifest: experiments/splits/validation.jsonl
  test_manifest: experiments/splits/test.jsonl
  checkpoint_selection: validation_success_then_earliest
  training_exploration: false
  episodes_per_condition: 100

budget:
  profile: pilot
  online_control_ticks: 50000
  max_learner_updates: 100000
  max_wall_hours: 6
  max_gpu_hours: 12
  max_artifact_gb: 100
```

Numbers above are **proposed pilot settings**, not tuned values or measured requirements. Validate the 30-second deadline, discount, and anchor scale on pilots. Reward is one on first success and zero otherwise; terminate on success, declared terminal failure, or deadline. Keep reward shaping as a separately declared setting.

Record whether success uses the native instantaneous insertion predicate or requires a declared stability duration. Preserve native success for reproduction; label a changed criterion and use it consistently for controlled comparisons.

For an upstream reproduction, preserve its reward convention and label the run accordingly. For controlled comparisons, resolve all methods to the common project contract.

The resolved configuration must include optimizer learning rates, batch sizes, target-network update rate, action-noise scale, precision, and worker placement. Begin from the working upstream settings, log the actual values, and tune a small predeclared grid only after a valid run. No hidden defaults should remain in the saved run configuration.

### 15.2 Commands to implement

```bash
# Audit local hardware, software, assets, and upstream interfaces.
python -m vla_adapt.cli doctor --profile smoke
python -m vla_adapt.cli lock-upstream

# Prepare fixed data splits and validate their integrity.
python -m vla_adapt.cli make-splits --task insertion
python -m vla_adapt.cli validate-data --task insertion

# Establish real simulator/model compatibility before learning.
python -m vla_adapt.cli smoke --task insertion --method frozen
python -m vla_adapt.cli evaluate --method frozen --split validation

# Common task preparation, then alternative frozen representations.
python -m vla_adapt.cli prepare-backbone --task insertion --profile pilot
python -m vla_adapt.cli train-representation --variant rlt --profile pilot
python -m vla_adapt.cli train-representation --variant history_predictive --profile pilot

# Small training run and fixed-manifest evaluation.
python -m vla_adapt.cli train --config configs/experiments/h1_pilot.yaml
python -m vla_adapt.cli evaluate --run RUN_ID --split validation

# Diagnostic tools and final artifact generation.
python -m vla_adapt.cli build-state-bank --run RUN_ID --split calibration
python -m vla_adapt.cli calibrate-critic --run RUN_ID --budget-profile smoke
python -m vla_adapt.cli make-report --experiment EXPERIMENT_ID
python -m vla_adapt.cli render-videos --manifest experiments/splits/showcase.jsonl
```

Implement `--dry-run` to validate and print resolved commands without launching them. Implement `resume` with contract-hash checks. Training should fail if assets are missing or incompatible, rather than download a vaguely similar checkpoint automatically.

Provide one documented command per milestone. Add new CLI commands only when they expose a real implemented capability.

## 16. Hardware and budget strategy

### 16.1 Profile before scaling

At M0 record:

- GPU models/count, available memory, driver/CUDA versions.
- CPU/RAM/disk, renderer availability, simulator backend.
- Model-load memory.
- One model inference, one real simulator rollout, and one learner update.
- Peak memory and time for each operation separately.

The shipped multi-GPU FlexRLT example is a reference configuration, not a proven minimum for this project. A smaller configuration must be demonstrated; do not promise that a particular single GPU will suffice. [S5]

Use three modes:

| Profile | Purpose | Budget policy |
|---|---|---|
| Smoke | Integration and numerical checks | One/few environments, a few transitions/updates, explicit short wall cap |
| Pilot | Detect learning and estimate costs | Small seed/condition set with both interaction and compute caps |
| Study | Selected scientific comparisons | Explicit matrix and total budget derived from pilot measurements |

CPU/mock tests can establish math and schema correctness. They cannot establish checkpoint quality, GPU feasibility, or robot-task performance.

### 16.2 Control storage and compute

- Cache frozen features when valid.
- Avoid storing duplicate full-resolution frames in every replay record.
- Keep a recoverable raw-data subset or source dataset for representation changes.
- Use compressed episode storage and indexed manifests.
- Checkpoint model/optimizer/replay metadata regularly and on budget stop.
- Stop expanding parallel environments when model memory or renderer contention dominates.
- Count GPU-hours as allocated GPU count multiplied by elapsed hours, and document idle allocation if relevant.
- Estimate total study cost as runs × measured per-run cost plus evaluation/calibration overhead.

A stopped budget is a partial run, not a failed method. Report achieved interactions and wall time. Do not silently give a slow method additional resources to reach a convenient endpoint.

## 17. Tests and acceptance gates

These are targeted correctness tests for consequential RL implementation risks.

| Test | Required assertion |
|---|---|
| Action contract | Controller dimensions, units, gripper convention, clipping, padding, and normalization agree |
| Native-policy parity | Adapter and native sampler agree for the same observation/noise |
| Checkpoint integrity | Required token/head weights load; missing modules are errors |
| Freeze/optimizer ownership | Only intended parameters update; no accidental reconstruction gradient reaches VLA |
| Decoder causality | With the readout held fixed, teacher forcing cannot expose token i or later targets to prediction i |
| Decoder use of token | Shuffle/remove readout and measure reconstruction change |
| Chunk reward | Hand-computed targets for one tick, ten ticks, and early interruption agree |
| Terminal versus cutoff | True terminal and finite deadline suppress bootstrap; artificial cutoff uses final observation |
| Auto-reset | No bootstrap/history crosses into a new episode |
| Applied versus issued actions | Delayed commands preserve causal labels; overrides are attributed to the selected action |
| Replay round trip | Sampled records preserve masks, elapsed ticks, versions, and action owners |
| History causality | Future sensors/actions/labels cannot enter the actor at time t |
| Partial reset | Reset only affected vector environments' history, queue, and jobs |
| Hidden dynamics | Perturbation changes behavior; hidden parameters stay out of policy inputs |
| Language | Same scene plus different commands reaches distinct valid target labels |
| Snapshot restoration | Identical replay from restored state reproduces outcomes within tolerance |
| Critic target | MC estimate uses the same reward, horizon, discount, entropy convention, and continuation policy |
| Timing | Results are unavailable before ready time; old-episode proposals are rejected |
| Dynamic edits | Canceled/modified prefixes cannot be reused as if still committed |
| PPO likelihood | Before-update rollout and recomputed log-probabilities agree under declared stochastic state |
| DSRL action labels | Replay stores actual selected latent; no fabricated demonstration-noise labels |
| Experiment integrity | Splits disjoint; test never used for checkpoint or gate selection |
| Resume | A resumed smoke run preserves counters, RNGs, target networks, and contract versions |

For chunk rewards include a numerical check: with `gamma=0.9`, rewards `[1,2]`, bootstrap value `3`, and no terminal, the target is `1 + 0.9*2 + 0.9^2*3 = 5.23`. At a true terminal it is `2.8`. For interruption after the first reward, use the endpoint and discount for one tick, not two.

Do not rerun the full suite after a prose-only change. Run tests that address actual modified contracts or remaining risks.

## 18. Concrete coding backlog

| Ticket | Implement/files | Depends on | Acceptance evidence |
|---|---|---|---|
| T01 | `doctor`, `upstream.lock.yaml`, asset manifests | None | Hardware report and actual pinned versions |
| T02 | Observation/action schemas and adapters | T01 | Native sampler and action parity |
| T03 | Split generation and episode storage | T02 | Disjoint episode manifests |
| T04 | Reward/termination adapter and evaluator | T02–T03 | Hand-checked returns and baseline episode table |
| T05 | Replay contract and target math | T04 | Terminal, chunk, and reset tests |
| T06 | Common SFT preparation and checkpoint selection | T03–T04 | Compatible reference policy and manifest |
| T07 | Pooling and token training | T06 | Frozen-feature checks and representation validation |
| T08 | Small head training | T05–T07 | Bounded learning run, counters, resume |
| T09 | Hidden friction and delay wrappers | T04–T05 | Perturbation and queue tests |
| T10 | History/prediction and recurrent baseline | T07–T09 | Matched feature experiments |
| T11 | State bank and critic MC evaluation | T05, T08 | Restore parity and return/advantage plots |
| T12 | Calibrated gate | T11 | Validation-selected threshold and held-out comparison |
| T13 | Multi-instruction task/data and retention evaluation | T03, T06 | Paired-instruction baseline and task matrix |
| T14 | LoRA PPO adapter | T02, T04, T06 | Gradient and likelihood checks |
| T15 | DSRL Panda adapter | T02, T04, T06 | Noise/action parity and valid latent replay |
| T16 | Logical timing scheduler | T05, T09 | Timestamp and prefix tests |
| T17 | Fresh-observation reactive controller | T08, T16 | Dynamic-task smoke and causality checks |
| T18 | Experiment launcher and statistical reports | T04 onward | Rebuilt tables/plots from stored logs |
| T19 | Videos, quickstart, and research report | Selected study runs | One-command reproduction of evidence |

The coding agent should begin with **T01–T05**. Do not start by implementing six independent training loops.

## 19. Deliverables and definition of done

### 19.1 Required software deliverables

- A runnable repository with pinned dependencies and model/data revisions.
- One compatible simulator/model baseline.
- Configured representations and adaptation methods, each with declared support status.
- Validated replay, history, timing, and evaluation contracts.
- Reproducible split manifests and experiment registry.
- Targeted tests, bounded smoke commands, and resume support.
- A clear explanation of differences from upstream methods.
- A report of incomplete ports or unmet gates.

### 19.2 Research outputs

The main report should answer:

1. Does the small RL policy improve the base model?
2. Does action-effect prediction add value beyond ordinary memory?
3. Where does the method fail under hidden dynamics?
4. Are critics accurate enough to rank corrections?
5. Does improved physical execution preserve command following?
6. How do adaptation interfaces trade off performance, interaction, and compute?
7. Does the reactive method work under controlled delay and measured runtime?

Include negative results and uncertainty. Do not require every hypothesis to succeed.

### 19.3 Portfolio demonstrations

Produce three primary demonstrations and one optional comparison:

1. **Precision and hidden dynamics:** matched insertion scenes before/after RL, including unseen friction or delay.
2. **Language preservation:** identical scenes with red/blue target instructions.
3. **Reactive control:** identical disturbance and delay, with baseline and reactive policy.
4. **Optional method dashboard:** RLT, LoRA, and DSRL learning/compute curves linked to fixed run IDs.

For each video overlay instruction, method, success/failure, elapsed physical time, and condition. Choose scenes by a fixed showcase manifest or a stated selection rule. Include representative failures; do not imply that a highlight reel measures average performance.

Export plots as standalone SVG/PDF/PNG and tables as machine-readable CSV/JSON. Save video and plot provenance.

### 19.4 Final acceptance

The project is ready for a portfolio when another person can reproduce a real baseline and generate the reported comparisons using documented commands and assets.

It is ready for a research submission only when the proposed contribution survives strong baselines, fair resource accounting, held-out evaluation, multiple training seeds, and a current related-work check. Publication is a possible outcome, not an implementation acceptance criterion.

## 20. Primary sources and implementation references

These references establish existing methods and software entry points. The proposed experiments, package layout, configuration schema, and acceptance criteria above are project design choices.

**[S1] RLinf-VLA paper.**  
[RLinf-VLA: A Unified and Efficient Framework for Reinforcement Learning of Vision-Language-Action Models, v3](https://arxiv.org/html/2510.06710v3).

**[S2] RL Token paper.**  
[RL Token: Bootstrapping Online RL with Vision-Language-Action Models, v2](https://arxiv.org/html/2604.23073v2).

**[S3] RL Token author explanation.**  
[Physical Intelligence: Precise Manipulation with Efficient Online RL](https://www.pi.website/research/rlt).

**[S4] RLinf RLT simulation/data guide.**  
[RL Token](https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/rlt.html).

**[S5] RLinf FlexRLT recipe.**  
[FlexRLT](https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/flexrlt.html).

**[S6] RLinf extension interfaces.**  
[FlexRLT Pluggable Components](https://rlinf.readthedocs.io/en/latest/rst_source/extending/flexrlt.html).

**[S7] Current RLT source and transition implementation.**

- [TD3 insertion configuration](https://github.com/RLinf/RLinf/blob/main/examples/embodiment/config/maniskill_rlt_stage2_td3_mlp.yaml).
- [Stage-1 configuration](https://github.com/RLinf/RLinf/blob/main/examples/sft/config/maniskill_rlt_stage1_sft_openpi_pi05.yaml).
- [Prefix feature implementation](https://github.com/RLinf/RLinf/blob/main/rlinf/models/embodiment/openpi/prefix.py).
- [Off-policy target implementation](https://github.com/RLinf/RLinf/blob/main/rlinf/algorithms/prefix_off_policy/base.py).
- [Replay adapter](https://github.com/RLinf/RLinf/blob/main/rlinf/algorithms/prefix_off_policy/replay.py).
- [RLinf main commit metadata](https://api.github.com/repos/RLinf/RLinf/commits/main).

**[S8] π0/π0.5 RL and LoRA integration.**

- [π0 and π0.5 RL guide](https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/pi0.html).
- [ManiSkill π0.5 PPO configuration](https://github.com/RLinf/RLinf/blob/main/examples/embodiment/config/maniskill_ppo_openpi_pi05.yaml).
- [LoRA guide](https://rlinf.readthedocs.io/en/latest/rst_source/guides/lora.html).

**[S9] DSRL paper.**  
[Steering Your Diffusion Policy with Latent Space Reinforcement Learning, CoRL 2025](https://proceedings.mlr.press/v305/wagenmaker25a.html).

**[S10] Original π0 DSRL implementation.**  
[nakamotoo/dsrl_pi0](https://github.com/nakamotoo/dsrl_pi0).

**[S11] RLinf DSRL implementations.**

- [DSRL guide](https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/dsrl.html).
- [π0.5 LIBERO DSRL configuration](https://github.com/RLinf/RLinf/blob/main/examples/embodiment/config/libero_spatial_dsrl_openpi_pi05.yaml).

**[S12] Real-Time EXPO-FT paper.**  
[Reinforcement Learning for Real-Time Vision-Language-Action Policies](https://arxiv.org/abs/2609.18207).

**[S13] Real-Time EXPO-FT code.**  
[pd-perry/expo-ft](https://github.com/pd-perry/expo-ft). Inspect `configs/model/realtime_expo_ft_pi_config.py`, `configs/model/rtc_pi_config.py`, `train_offline_rtc.py`, and `expo_ft/utils/loop_utils.py` before a faithful port.

**[S14] RLinf RTC evaluation guide.**  
[Real-Time Control](https://rlinf.readthedocs.io/en/latest/rst_source/guides/rtc.html).

**[S15] Related work for the memory/representation novelty check.**  
[Recursive Belief Vision Language Action Models, v3](https://arxiv.org/abs/2602.20659v3).

Before implementation, resolve moving repository URLs to the selected commit and preserve paper versions. Before submission, refresh the literature review and record how the precise contribution differs from these methods.



