# Permanence under action — implementation plan (revised)

Do action-conditioned JEPA world models update a hidden object's position from their own actions, and can a planner use it?

Revised Dec 31, 2026 · @Shubham · replaces the Dec 26 version; the change log is at the end

## Research question and claim

An agent that pushed an object somewhere should know where it is, even when it can no longer see it. That takes two abilities: **remembering** where the object was, and **updating** that position when its own actions move the object unseen. This project measures the two separately.

The claim to test: **an action-conditioned JEPA can remember where a hidden object was and still fail to update that position from its own actions, and the failure shows up in planning, not only in probes.**

This is a hypothesis. Each outcome gives a paper:

| Remembers? | Updates? | What the paper says |
| --- | --- | --- |
| Yes | No | A precise, nameable failure: snapshot memory. The headline case |
| Yes | Yes | First positive evidence of permanence under action in this model family |
| No | No | Forgetting comes first; the paper is a retention characterisation |

**Pilot result, Dec 31, 2026 (two seeds):** the second row looks most likely. The model remembered every time and scored 0.93 and 0.95 on updating, where the tracker is 1. In planning it returned to a moved object in only 27 to 67% of episodes, against 79 to 99% for the tracker. In the pilot, about half of those failures came from the belief. On the five main seeds it looked like about two thirds, but a later check showed that the model's state holds the position precisely and that most of the loss is in reading its imagined view (see `RESULTS.md`). Details are in `PREREGISTRATION.md`.

## What is established, and what is open

**Verification status:** checked on Dec 31, 2026 from abstracts and partly from full texts. Items marked † came from a machine summary of the full text. Confirm every number against the paper before it enters a draft.

| Finding | Source | Consequence here |
| --- | --- | --- |
| The released V-JEPA 2 predictor keeps a just-hidden moving object for about one tubelet (0.27 s), then reads below chance. Static objects are partly kept | [Tracking Is Not Permanence](https://arxiv.org/abs/2610.07355) | The passive result we extend |
| Retraining only the predictor on synthetic containers raises belief from 0.05 to 1.00 | Same paper | Occlusion-aware training is **prior work**, not our fix |
| V-JEPA 2-AC, the action-conditioned model, was not probed | Same paper, introduction | The citable gap |
| Video models, V-JEPA 2 included, do not maintain objects under occlusion; the deficit grows with duration† | [Feedforward Video Foundation Models Bind Objects…](https://arxiv.org/abs/2612.43294) | Must cite. No actions, no planning |
| V-JEPA 2 encodes an agent's belief but does not predict with it; updating is weaker than retaining | [Knowing Without Expecting](https://arxiv.org/abs/2612.44217) | Closest to our remember/update split. No actions, no planning |
| Completing occluded tokens helps planning when the start image is masked | [PhiJEPA](https://arxiv.org/abs/2611.27516) | Masks one start observation; does not measure retention over time |
| Success falls from 92% to 41% with the real simulator as targets move further away | [The Planning Limits of Latent World Models](https://arxiv.org/abs/2609.39235) | Keep horizons short so planning limits do not mask belief limits |
| Under the latent cost, exact dynamics match the learned model at 75 steps (15% vs 16%), but do better at 50 steps (about 40% vs 22%†) | [Short Hops, Long Plans](https://arxiv.org/abs/2612.11606) | Supports the row above only at the longest horizon |
| Planning under occlusion with an action-conditioned, object-centric model | [SCOUT](https://arxiv.org/abs/2611.01600) | Not a JEPA; does not measure retention |

[Recursive Self-Models](https://arxiv.org/abs/2611.39342) attributes the finite-budget search claim to other work. Do not count it as independent confirmation.

**The gap:** none of the papers checked combines an action-conditioned JEPA, retention and updating measured against hidden duration, and planning success under occlusion. This field moves monthly, so repeat the search at the start of phases 0, 3 and 6.

## Hypotheses

Fix these before the main runs. Scores are defined under Metrics. "k" is the number of hidden steps.

**H1 — Remembering and updating dissociate (headline).** The action-conditioned model's memory score R exceeds its update score U.

- Supported if the 95% interval of R − U, averaged over k = 8 and 16, lies above 0.2.
- Refuted if that interval lies below 0.2. Otherwise inconclusive.
- R itself must be clearly above zero (lower bound over 0.25). If not, the model simply forgets.

**H2 — Actions help updating, not remembering.** Compared with the same model given no actions, action-conditioning raises the object gain in Task B but changes nothing in Task A.

- Supported if the paired gain difference is at least 0.15 and its interval excludes 0.
- Refuted if the interval lies within ±0.15.
- Task A is the negative control: the object and agent are both still while hidden, so the difference should lie within ±10 percentage points.

**H3 — The belief failure causes the planning failure.** On Task B, episodes with a larger error in the decoded gap between agent and object fail more often at the same k.

- Supported if the within-k slope excludes 0.
- If planning succeeds while the readout is at chance, rerun the leak checks, then the state probe, then the state swap. If all three are clean, report it as a finding about the readout.

**E1 — Self-caused versus world-caused occlusion (exploratory).** Tested in Task C. It has no planning readout and is the first thing to drop.

## Task suite

| Task | Question | Object moves while hidden? | Readout | Reference level | Status |
| --- | --- | --- | --- | --- | --- |
| A. Two-cell drawer | Does it remember? | No | First cell entered | 50% | Core |
| B. Push, retreat, return | Does it update? | Yes, by the agent, on half the episodes | Object gain; return success by episode type | Snapshot, body and no-vision policies | Core |
| F. Act or abstain | Does it know the object is gone? | No | Reach or withhold | 50% | Optional |
| C. Matched occluder | Does causing the occlusion matter? | No | Probe only | Shuffled actions | Exploratory |

### Common setup

| Parameter | Value |
| --- | --- |
| World | Unit square, y up |
| Observation | 64 × 64 RGB, direct rasterisation, no antialiasing |
| Action | 2D velocity in \[-1, 1\], scaled by 0.06 per step |
| Agent / object radius | 0.05 / 0.045 |
| Peek | 6 steps, object visible |
| Episode length | At most 48 steps |
| Lid token | One input to every model: is the lid open or closed at the next step |

**The lid token** lets us ask a model, "if the lid opened now, what would you see?" The planner and the main readout both use that imagined reveal, so no goal image is needed.

### Task A — two-cell drawer

- Drawer region x in \[0.55, 1.0\]. A solid divider at y in \[0.45, 0.55\] separates the cells.
- Object at x 0.78, in the top (y 0.75) or bottom (y 0.25) cell, uniformly at random.
- Lid covers x in \[0.60, 1.0\], y in \[0.05, 0.95\]. The agent is drawn above it.
- **Hold phase.** After the lid closes, the environment forces zero action for k steps. The agent cannot store the answer by drifting towards a cell.
- **Go phase.** The agent then has 12 steps. From a start at (0.21, 0.5), a prototype search needed 8 steps to reach either cell.
- **Choice.** The first cell entered is the answer and ends the episode. Contact under the lid gives no visible signal.
- Conditions: informative peek, and uninformative peek with the lid closed from the start.

The misleading peek is gone. To the model it is the informative trial for the other cell, so its success rate is one minus the informative rate and adds no evidence. The state swap below replaces it.

### Task B — push, retreat, return

The headline task. A one-dimensional corridor holds the agent on the left and the object on the right. After the peek a lid covers the **whole corridor, agent included**.

- Agent start x uniform in \[0.11, 0.30\]; object 0.06 to 0.30 beyond contact. Both are visible in the peek.
- **Hidden script, k steps, identical across models.** The agent advances, then retreats. On half the episodes it moves the object by 0.06 to 0.35; on the rest it stops at least 0.06 short. The peek does not reveal which.
- **Return, 12 steps, still hidden.** The planner must bring the agent back to the object without shoving it. Success is a final gap of at most 0.03 and a shove of at most 0.03.
- **Probes** read the belief at the end of the script, before the return.

**Why not "leave the object at depth g"?** An earlier version used that goal. The object always ends one contact distance ahead of the agent's furthest point, so a planner can succeed by tracking only the agent.

| Belief | Object moved | Object not moved |
| --- | --- | --- |
| Oracle | 100% | 100% |
| Snapshot: object where last seen | 0% | 100% |
| Body: object just past the agent's furthest point | 100% | 0% |
| Best policy with actions but no vision | 97 to 98% | 51 to 54% |

These are Phase 1 results over k = 8, 12, 16 and 30. **Always report the two episode types separately.** A policy with no vision scores about 75% overall. A model shows a usable, updated belief only if it beats the snapshot on moved episodes *and* the no-vision policy on the others.

### Task F — act or abstain (optional)

Task A, but on a random half of episodes the object is visibly removed late in the peek. The agent reaches only if the predicted probability of presence exceeds 0.5. This catches a model that reports the last place it saw an object, even after seeing it leave. It does not rescue Task A, where "there is an object somewhere" already scores only 50%.

### Task C — matched occluder (exploratory)

A disc slides over a static object and stays for k steps. The frames are **pixel-identical** across conditions; only the action input differs.

| Condition | What moves the disc | Action input |
| --- | --- | --- |
| Self | The agent | The true actions |
| World | A script replaying the same path | Zero |
| Shuffled | A script replaying the same path | Actions from another episode |

Training must include self- and world-driven occluders in equal numbers. The object does not move, because a random hidden displacement would be unknowable.

### Leak checks, before any training

All passed on Dec 31, 2026. Rerun `phase1_gate.py` after any change to the environment.

- [x] **Pixel identity.** Task A: closed-lid frames are bitwise identical for both cells. Task B: all closed-lid frames are identical whatever the hidden state.
- [x] **Uniform positions** over cells, starts and gaps, with the peek uninformative about whether the object will move.
- [x] **No reveal during evaluation** before the readout is taken.
- [x] **Blind policy** at 50% on Task A; no-vision level computed and reported on Task B.
- [x] **Object and agent travel separable** in Task B: report the correlation at every k (0.80 to 0.85 in Phase 1; the four-term fit still separates the strategies).
- [x] **Bitwise replay** from a seed.

## Models

### In-house models

A small CNN encoder that sees one frame at a time, and a **recurrent predictor** whose state carries the belief. Single frames are enough because velocity is the action, and a frame stack would let the first hidden steps still see the peek. The recurrent state is a deliberate choice: with a short context window, forgetting would be guaranteed once the peek leaves the window, and we would be measuring the window.

| Variant | Action input | Objective | Purpose |
| --- | --- | --- | --- |
| **AC** | True actions | Latent prediction | Model under test |
| **No-action** | Zeroed | Latent prediction | Passive control for H2 |
| **Shuffled-action** | From another episode | Latent prediction | Rules out "extra input helps" |
| **AC, no reveals** | True actions | Latent prediction | Does the training data explain the result? |
| **Reconstruction** | True actions | Pixel decoder | Does a decoder help? |
| **Supervised tracker** | True actions | True object position | Ceiling: the task is learnable with this network |

Same trunk, data and training steps throughout. Target 3 to 5M parameters.

### Training data decides whether memory is possible

A closed-lid frame contains no object. If training never reopens the lid, nothing rewards a model for remembering, and failure is guaranteed by the data.

- Training episodes therefore end with a reveal after 1 to 30 hidden steps, with extra weight on short ones. Planning adds 12 more hidden steps, so planning at k = 30 reaches 42 and is reported as extrapolation.
- **The reveal has its own loss term, weighted 5.** Averaged with the easy peek frames, it was barely learned. The extra weight does not pull on the target embedding; otherwise the encoder drops whatever is hard to predict.
- The loss must run across the hidden period to the reveal: after the peek, half the batches use the model's own predictions and half use real closed-lid frames.
- The *AC, no reveals* variant measures how much this matters.
- Train one model on a mixed corpus of all tasks, not one per task.

### Collapse

Use one anti-collapse mechanism. Log embedding variance and effective rank every epoch, as a diagnostic.

### Released models

- **LeWorldModel** is the external check. Its code is public, so retrain it on our episodes with the lid token added to the action. It expects 224 × 224 input and keeps about 3 frames of history†. Label forgetting beyond that window as an architectural limit. Whether it trains on 6 GB is untested; settle that in phase 0.
- **V-JEPA 2-AC** is out of the core plan. It expects 256 × 256 robot video, 7-D actions and 7-D arm state, so a failure on coloured discs would be uninterpretable. Say plainly in the paper that it remains untested. Probing it on rendered robot-arm scenes is a separate project.

## Baselines and planner

| Reference | Objection it answers | Expected |
| --- | --- | --- |
| Oracle with true state | "Is the task solvable?" | Near ceiling; run it first |
| Blind policy | "Is vision needed?" | 50% on A; on B, about 97% if moved and 51 to 54% if not |
| Snapshot planner | "Is updating needed?" | Zero on B when the object moved |
| Supervised tracker | "Can this network learn it?" | High on A and B |

The no-action model cannot rank action plans, so H2 is tested with probes only. Planning compares AC, reconstruction and the references.

**Planner.** CEM with 256 samples and 4 iterations, tuned once on the oracle and then frozen. Each plan is scored by imagining it, imagining the lid opening at the end, and reading out the result:

- Task A: predicted distance between agent and object.
- Task B: predicted gap between agent and object, plus how far the object would be shoved.

The readout is trained **only on real frames where the object is visible**, with the same recipe for every model. It never sees hidden-state labels.

## Metrics

### Two regimes, reported separately

- **Imagined:** after the peek the model runs on its own predictions and the actions.
- **Observed:** it also receives each closed-lid frame, as it would when replanning.

The observed regime is primary, because it is what a planner faces.

### Where to read the belief

Do not probe the predicted latent of a closed-lid frame. A perfect prediction of that frame contains no object. Use:

1. **Imagined reveal (primary).** Predict the frame with the lid open and apply the visible-frame readout.
2. **Linear probe on the recurrent state (secondary).** Trained on hidden-state labels with an episode-level split. It shows information is present, not that the model uses it.

### Scores

- **Memory score R** (Task A): accuracy rescaled so that 50% is 0 and 100% is 1, divided by the tracker's score.
- **Task B gains:** fit the decoded object position on four quantities together: the object's start, the agent's start, the object's hidden travel and the agent's hidden travel.
  - *Seen gain* is the coefficient on the object's start: 1 if the last seen position is remembered.
  - *Object gain* is the coefficient on the object's travel: 1 is perfect updating, 0 is a snapshot.
  - *Body gain* is the coefficient on the agent's travel. A high value means the model tracks its body, not the object.
- **Update score U:** object gain divided by the tracker's object gain.

**Both start positions must be in the fit.** An earlier version left them out, and a model that always guessed the same spot scored a perfect object gain of 1.0 at k = 8. The corrected fit gives that model 0. `phase1_gate.py` now checks this.

Also report the memory curve over k, its half-life, task success over k, and the informative-minus-uninformative gap on Task A.

### State swap: causal evidence that the belief is used

At lid closure, replace the model's state with the state from a paired episode with the other cell. If the planner uses that belief, its choice should flip. Report the flip rate.

Never average scores across tasks. The difference between them is the result.

## Protocol

| Quantity | Value |
| --- | --- |
| Training seeds | 5 per variant; raise if the pilot shows wide seed variance |
| Episodes per condition | 200, about ±7 points at 50% success |
| Hidden steps, Task A | 1, 4, 8, 16, 30 |
| Hidden steps, Task B | 8, 12, 16, 30 |
| Hidden steps, Task F | 8, 16 |

With 200 episodes and a simulated decoding error of 0.03, the gain estimate has a 95% half-width of 0.10 at k = 8 and 0.07 at k = 16, before seed variance.

- **Unit of analysis is the seed.** Compute each score per seed, then a paired t-interval over seeds. Show every seed as a point.
- A bootstrap over episodes within seeds is a secondary check; five seeds are too few to bootstrap alone.
- Apply Holm correction across H1 to H3. E1 and Task F are labelled exploratory.
- **Preregister** hypotheses, thresholds and tests after the pilot and before the main runs. Discard the pilot seeds.
- Version the environment, log every config, and release the environment and probe code.

## Compute budget

Training times come from the pilot on the project's RTX 4050 (6 GB), including data generation. Planning times come from an earlier stand-in model of 5.9M parameters and still need measuring with the real one.

| Item | Measured or derived |
| --- | --- |
| One AC run, 16,000 steps, batch 128 | 21 and 30 min |
| One tracker run, same settings | 15 and 19 min |
| 6 variants × 5 seeds, one at a time | about 11 to 15 h; reconstruction takes about 1.3 times as long as AC |
| One planning step, horizon 14 / 30 | 26 ms / 59 ms |
| Planning evaluation, one variant, 5 seeds | about 1.9 h |

The original design came to about 4.5 to 18 days of planning **per variant** (120,000 episodes, replanning every step, small transformer predictor). The saving comes from the recurrent predictor, no planning during holds, and fewer conditions.

**If time runs short,** cut in this order: Task C, Task F, reconstruction, shuffled-action. Never cut AC, no-action, the tracker or the oracle.

## The fix

Attempt one only if H1 is supported. Training with reveals is already in the main design and is prior work for passive models, so it does not count as our contribution.

1. **Dense reveal loss.** At random hidden steps, branch the simulator, open the lid and train on what would be seen. This gives an updating signal throughout the blind period. It needs a simulator, which is a stated limitation.
2. **Explicit object slot.** A part of the state that persists unless an action or observation changes it. More likely to work, and more likely to be called a special case.

**Success criterion:** the fix must raise both object gain and Task B planning success, on longer hidden periods and on push–retreat–push scripts absent from training. Match parameter count. If neither works, report that.

## Timeline and gates

Sixteen weeks, solo. These are planning estimates.

| Phase | Weeks | Work | Gate at the end |
| --- | --- | --- | --- |
| 0. Viability | 1 | Read the core papers in full; repeat the search; test LeWorldModel training on 6 GB | **Stop** if the gap has closed |
| 1. Environment (**gate passed**) | 2–4 | Tasks A and B, leak checks, oracle, planner | **Stop and repair** unless the oracle reaches 95% on A and 90% on B and every leak check passes |
| 2. Pilot (**gate passed**) | 5–6 | AC and tracker, 2 seeds; validate the imagined reveal; preregister | **Stop and repair** unless the tracker's gain is at least 0.9 and readout error on visible frames is at most 0.015, about one pixel (Task B's tolerance is 0.03) |
| 3. Main result (**done**; see `RESULTS.md`) | 7–9 | All variants, H1 to H3 | **Fork** by the outcome table; every branch is reportable |
| 4. Generality and fix (**closed**: LeWorldModel check inconclusive, see `LEWM_CHECK.md`; no fix, because H1 was refuted) | 10–12 | LeWorldModel; the fix, if H1 holds | Did the fix move planning as well as gain? |
| 5. Optional tasks | 13–14 | Tasks F and C | None |
| 6. Write and release | 15–16 | Paper, figures, code | Repeat the literature search |

## Risks

| Risk | Severity | Mitigation |
| --- | --- | --- |
| Scooped; three related papers appeared between October and December 2026 | High | Lead with updating under action; repeat the search each phase |
| The task leaks hidden state | Fatal if missed | Leak checks; four-term gain; agent hidden in Task B |
| The imagined reveal is poor even for visible objects | High | Phase 2 gate; the state probe as a second reading |
| The tracker fails on Task B | High | The network or data is at fault; fix before testing JEPAs |
| "It is only dead reckoning" | Medium | The retreat separates object from agent; report both gains |
| "It is only a toy" | Medium | LeWorldModel as external check; scope claims to the models tested |
| Seed variance swamps the effect | Medium | Pilot, then fix the seed count before the main runs |

**Null result.** If models remember and update well, or fail at both, the work still yields the first measurement of both abilities in action-conditioned JEPAs, plus a reusable environment. That suits a workshop or TMLR, not a strong main-conference submission.

## Deliverables and venues

- Open-source environment with leak checks, and probe and evaluation code
- Memory and update curves for each model
- Preregistration note
- Paper of 8 to 9 pages

Aim for a workshop or TMLR. A main conference is realistic only with a clear H1 result, the LeWorldModel check and a fix that improves planning.

## Open decisions

The plan runs on these defaults until you change them.

- [ ] **Deadline or venue.** Default: none, so all phases stay.
- [ ] **Compute.** Default: the RTX 4050 only.
- [ ] **Solo or co-authored.** Default: solo.
- [ ] **Cost of a null result.** Decide before phase 3.

## Change log from the Dec 26 version

| Problem | Change |
| --- | --- |
| *New:* training length and cost were guesses | Set to 16,000 steps in tuning; costs replaced with pilot timings |
| Task B: the visible agent revealed the object | The lid covers the agent too |
| Task B: object and agent positions moved together | Added the retreat and the multi-term gain |
| *New:* the Task B gain gave a constant guess a perfect score | Both start positions are now in the fit |
| *New:* the Task B goal could be met by tracking only the agent | The agent must return to the object; half the episodes never move it |
| Task C: the hidden displacement was unknowable, then visible | Pixel-identical conditions that differ only in action input; now exploratory |
| No usable, leak-free planning goal | Imagined reveal with a readout trained on visible frames |
| The passive model was asked to plan | H2 uses probes only; the snapshot planner is the planning control |
| Memory could mean the context window | Recurrent state; imagined and observed regimes |
| Task A: the agent could store the answer in its position | Hold phase |
| H1 was tested where actions carry no information | Task B moves into the main phase; Task A is the negative control |
| The misleading peek duplicated the informative one | Replaced by the state swap |
| *New:* training might never reward memory | Reveals in training, plus a no-reveal variant |
| *New:* the probe read a latent that should not contain the object | Imagined reveal and state probe |
| H4 could not be refuted | Now H3, with a rule for each disagreement |
| Overlapping intervals used as a test | Paired differences with preset margins |
| First fix already published for passive models | Moved into the main design; new fixes proposed |
| Evaluation far over budget | Resized from measured timings |
| Frame-stack GRU expected to fail Task B | Dropped: given actions, it could learn it. The supervised tracker takes its place |

## Sources

- [Tracking Is Not Permanence: What Video World Models Keep of a Hidden Object](https://arxiv.org/abs/2610.07355)
- [Feedforward Video Foundation Models Bind Objects but Do Not Maintain Them Under Occlusion](https://arxiv.org/abs/2612.43294)
- [Knowing Without Expecting: V-JEPA 2 Encodes What Agents Believe but Does Not Predict With It](https://arxiv.org/abs/2612.44217)
- [PhiJEPA: Robust Visual Representations for World Models via Denoising Latent Predictions](https://arxiv.org/abs/2611.27516)
- [The Planning Limits of Latent World Models](https://arxiv.org/abs/2609.39235)
- [Short Hops, Long Plans: Training-Free Long-Horizon Planning with JEPA World Models](https://arxiv.org/abs/2612.11606)
- [Recursive Self-Models for Efficient and Long-Horizon JEPA Planning](https://arxiv.org/abs/2611.39342)
- [SCOUT: Planning under Occlusion via Object-Centric World Model Rollouts](https://arxiv.org/abs/2611.01600)
- [LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels](https://arxiv.org/abs/2603.19312) · [code](https://github.com/lucas-maes/le-wm)
- [V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning](https://arxiv.org/abs/2506.09985)

Also read: [Slot-JEPA](https://arxiv.org/abs/2610.28074) and [MemWM](https://arxiv.org/abs/2610.19683), both action-conditioned JEPA planners. No occlusion tests turned up in either†. The [relay/lookup working paper](https://github.com/hdmGOAT/vjepa-relay-lookup) studies hidden-object memory in V-JEPA 2 encoders.
