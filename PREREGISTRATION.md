# Preregistration: permanence under action

> **Status: pilot-informed preregistration.** H1 was written before any model was trained and is unchanged. H2 is a design check, not a discovery about JEPAs. H3's gap-error metric was selected after the planning pilot and before any main run; the object-position slope is reported but does not decide H3. Tuning and pilot seeds are excluded from main results.

**Not frozen until the author signs at the end.**

Drafted Dec 31, 2026, before any main run. Full background is in the implementation plan.

## Question

Can an action-conditioned JEPA remember where a hidden object was, and does it update that position from its own actions while the object is hidden?

## What has already been seen

Disclosed so that readers can judge how independent these predictions are.

- Tuning used throwaway seeds 1 and 2. Pilot runs used seeds 1000 and 1001. None of these seeds will appear in the main results.
- The last tuning run (one seed, 8,000 steps) recovered the drawer cell every time and had a Task B object gain near 0.8. **That points against H1.**
- **The pilot points against H1 more strongly.** R − U was 0.07 and 0.05, against a threshold of 0.2 (see Pilot results). H1 was written before any model was trained and is kept unchanged.
- The Task B gain metric was corrected during tuning, because a constant guess could score 1.0. The correction was made on simulated strategies, not to change a model's result.
- **H2 is close to guaranteed by the design.** In Task B the lid hides the agent too, so a model without true actions cannot know whether the object moved. Its object gain should be near 0. Supporting H2 confirms that the setup works; it is not a discovery about JEPAs.
- The four other variants were tried on tuning seed 2 for 3,000 steps before this was signed (see Variant check). They showed the pattern H2 predicts.
- The pilot models were run in the planner before this was signed (see Planning pilot). **H3's error measure was chosen after seeing that result.** H3 first said only "decoded position error". The gap error was picked because the task depends on the gap, and because the object's position alone showed little link to failure. In the pilot the gap error predicts failure on both seeds, so H3 is likely to be supported.

## Models and data

| Item | Fixed value |
| --- | --- |
| Main variants | AC; no-action; shuffled-action; AC without reveals; reconstruction; supervised tracker |
| Trunk | CNN encoder on single frames, 128-d embedding, 640-d recurrent state |
| Training | 16,000 steps, batch 128, AdamW at 5e-4 with warm-up and cosine decay |
| Loss weights | Anti-collapse 10; reveal 5. The extra reveal weight does not pull on the target embedding |
| Reveals in training | After 1 to 30 hidden steps |
| Main seeds | 2000 to 2004. Seeds 1 and 2 (tuning) and 1000 and 1001 (pilot) are not reused |
| Evaluation | 1,000 probe episodes and 200 planning episodes per condition; same episodes for every model |

All variants share this trunk, data and schedule. Runs with the same seed see the same episodes. Each variant differs from AC as follows:

| Variant | Difference from AC |
| --- | --- |
| No-action | Every action is zero, in training and evaluation |
| Shuffled-action | Actions come from another episode of the same task, in training and evaluation |
| AC without reveals | Never rewarded for predicting the reveal. The anti-collapse term and the readout still use the reveal frame, as in every variant |
| Reconstruction | Trained on pixels through a decoder (pixel weight 100), with no anti-collapse term. The predictor also learns to match the encoder's embeddings, with a detached target |
| Supervised tracker | Trained on true positions |

The no-reveal model is never trained to predict an open lid after a closed one, so its imagined reveal cannot show whether it remembers. Its state probe is reported next to it.

## Measures

- **Primary regime:** observed. The model receives every closed-lid frame. The imagined regime is secondary.
- **Primary reading:** the imagined reveal, read by a head trained only on real open frames. The linear probe on the state is secondary.
- **R, memory (Task A):** (accuracy − 0.5) / 0.5, divided by the tracker's value.
- **U, updating (Task B):** object gain divided by the tracker's object gain. Object gain is the coefficient on object travel in a fit that also includes object start, agent start and agent travel.
- **Planning success (Task B):** always reported separately for moved and not-moved episodes.

Tracker values are averaged over its five seeds at the same k.

## Hypotheses and decision rules

All intervals are 95% t-intervals over the five seeds. For H1 and H2, scores are averaged over k = 8 and 16 within each seed. `analysis.py` applies every rule in this section.

"Interval above x" means its lower bound is greater than x. "Interval below x" means its upper bound is less than x.

**H1. Remembering exceeds updating.**

1. **The "model forgets" rule takes precedence.** If the lower bound of R is 0.25 or less, the conclusion is "the model forgets", whatever R − U is.
2. Otherwise, apply the R − U rule:
   - Meets the rule for support if the interval for R − U lies above 0.2.
   - Refuted if it lies below 0.2.
   - Otherwise inconclusive.

**H2. Actions help updating, not remembering.** Paired by seed, AC minus no-action.

- Negative control, checked first: the interval for the Task A accuracy difference must lie within ±0.10. If it does not, H2 is not interpreted.
- Meets the rule for support if the mean object-gain difference is at least 0.15 and its interval lies above 0.
- Refuted if its interval lies within ±0.15.
- Otherwise inconclusive.

**H3. The belief failure causes the planning failure.** Task B, AC model.

H3 is confirmatory for the main run but pilot-informed: the gap error was chosen after the planning pilot because it predicts failure on both pilot seeds. The object-position slope is reported as a secondary check and decides nothing.

- **Error:** the absolute error in the decoded distance from agent to object at the end of the script, before the return. It is read from the imagined reveal in the observed regime.
- For each seed, regress failure on this error with k as a factor (logistic), over k = 8, 12 and 16. `planning_eval.py` does this.
- Not testable if fewer than 5% or more than 95% of episodes fail, pooled over the five seeds, or if every episode of some seed ends the same way. In that case report the success rates only.
- Meets the rule for support if the interval of the five slopes lies above 0.
- Otherwise inconclusive.
- Support means that larger gap errors go with more failures. It does not mean that they explain every failure.

**Multiple tests.** Holm correction is applied to exactly these three p-values, each from a two-sided t-test over the five seeds:

| Hypothesis | Quantity per seed | Tested against |
| --- | --- | --- |
| H1 | R − U | 0.2 |
| H2 | Object gain, AC minus no-action | 0 |
| H3 | Slope of failure on gap error | 0 |

- H2's 0.15 is a minimum size for the mean difference. It is part of the interval rule and is not tested separately.
- A hypothesis is called **supported** only if it meets its interval rule **and** its Holm-corrected p-value is below 0.05. Otherwise it is reported as refuted or inconclusive according to its interval rule. If it meets the rule for support but fails the correction, it is inconclusive.
- "Refuted" rests on the uncorrected interval.
- The correction always covers three tests. A hypothesis that ends as "the model forgets", "not interpreted" or "not testable" enters with p = 1.

**What counts as a usable, updated belief in planning.** AC must beat the snapshot planner on moved episodes *and* the best no-vision policy on not-moved episodes. Beating only one is reported as snapshot memory or body tracking. This is a description of the mean success rates and is not one of the three tests.

## Exclusions and stopping

- A run is excluded only if its loss becomes non-finite or the process crashes. It is then rerun with the same seed. If it fails again, the experiment stops and this is reported. Reruns are logged in `runs/main/reruns.txt`.
- The primary analysis includes all non-excluded seeds. Seeds flagged for visible-frame readout error above 0.015 are kept in the primary analysis and also reported in a sensitivity analysis excluding them. Tracker averages use all five tracker seeds in both.
- A seed is flagged if its AC or its no-action model exceeds the limit on any coordinate.
- No seeds are added after results are seen.

## Exploratory, not confirmatory

Tasks C and F; the imagined regime; k = 30 planning, which goes beyond the trained range; the no-reveal and reconstruction variants; LeWorldModel; any fix.

## Pilot results

Run Dec 31, 2026 with the settings above: AC and tracker, seeds 1000 and 1001. **The gate passed on both seeds.** The limits were set before the pilot and not changed. Full output: `results/pilot_gate.json`.

| Check | Limit | Seed 1000 | Seed 1001 |
| --- | --- | --- | --- |
| Tracker object gain, lowest of k = 8, 12, 16 | at least 0.9 | 0.988 | 0.990 |
| Tracker Task A accuracy, worst k | at least 0.95 | 1.00 | 1.00 |
| Readout error on real open frames, worst coordinate | at most 0.015 | 0.0046 | 0.0055 |
| Imagined reveal, object error after one hidden step | at most 0.03 | 0.021 | 0.017 |
| Imagined reveal with nothing to remember, accuracy | 0.5 ± 0.052 | 0.491 | 0.491 |

The last row is the same for both seeds because both models face the same episodes, so it is one check, not two.

**Imagined reveal.** Its object error stays between 0.006 and 0.021 for reveals after 1 to 28 hidden steps. Reading the real frame gives 0.003 to 0.007. Error is larger on Task B (0.015 to 0.021) than on Task A (0.006 to 0.018).

**AC scores, observed regime.** These were not part of the gate.

| Measure | Seed 1000 | Seed 1001 |
| --- | --- | --- |
| R, k = 8 and 16 | 1.00 | 1.00 |
| U from the imagined reveal, k = 8 and 16 (primary) | 0.93 | 0.95 |
| **R − U (primary)** | **0.07** | **0.05** |
| U from the state probe, k = 8 and 16 (secondary) | 0.95 | 1.00 |
| Raw object gain from the imagined reveal, k = 8 / 12 / 16 / 30 | 0.97 / 0.93 / 0.87 / 0.86 | 0.98 / 0.94 / 0.90 / 0.89 |

R and U divide by the tracker's value averaged over its two pilot seeds.

**What this means for the predictions**

- H1 is likely to be refuted. Two seeds do not decide it.
- Task A accuracy is at its ceiling, so R cannot separate good models from each other.
- H3 needs at least 5% of planning episodes to fail. The planning pilot below shows that it is testable.
- H2 had no evidence at the time of the pilot. The check below came later.

## Variant check

Run Jan 1, 2027 on tuning seed 2 with 3,000 steps, not the full 16,000. It checks that the variants work and is not a result. Scores use the imagined reveal in the observed regime.

| Variant | Task A accuracy, all k | Object gain, k = 8 / 12 / 16 / 30 |
| --- | --- | --- |
| AC | 1.00 | 0.79 / 0.73 / 0.61 / 0.59 |
| No-action | 1.00 | 0.00 / 0.00 / 0.00 / 0.00 |
| Shuffled-action | 1.00 | −0.01 / 0.01 / 0.00 / 0.00 |
| AC without reveals | 0.51 to 0.52 | 0.00 / 0.00 / 0.00 / 0.00 |
| Reconstruction | 1.00 | 0.86 / 0.84 / 0.79 / 0.77 |

The no-reveal model's state probe still recovers the cell every time. Its state holds the object's cell, although nothing rewarded it for that.

**Visible-frame readout.** At 3,000 steps the no-action and shuffled-action models misread the agent's position by up to 0.057, over the 0.015 limit. AC (0.025) and AC without reveals (0.016) were over it too. A full 16,000-step no-action run on seed 2 brought its worst error to 0.0113, so the limit is unchanged. Its object gain stayed at 0.00 and its Task A accuracy at 1.00. The other three new variants have not been run at full length.

## Planning pilot

Run Jan 1, 2027 on the pilot models, with 200 episodes per condition. Output: `results/pilot_planning.json` and `results/pilot_planning_tracker.json`. Each cell shows seed 1000 / seed 1001.

| Task B success | k = 8 | k = 12 | k = 16 | k = 30 |
| --- | --- | --- | --- | --- |
| AC, object moved | 45% / 67% | 42% / 49% | 44% / 49% | 27% / 29% |
| AC, object not moved | 87% / 83% | 89% / 81% | 83% / 82% | 78% / 72% |
| Tracker, object moved | 99% / 96% | 93% / 87% | 87% / 79% | 89% / 84% |
| Tracker, object not moved | 100% / 100% | 100% / 100% | 100% / 99% | 100% / 99% |

- Both models succeed on every Task A episode.
- AC beats the snapshot planner on moved episodes (0%) and the best no-vision policy on not-moved episodes (51 to 54%), so it meets the criterion for a usable, updated belief. It is still far below the tracker.
- H3 is testable: 34% and 31% of AC episodes fail over k = 8, 12 and 16.
- **Source of the failures.** Giving AC's belief to a planner with the true physics raises success on moved episodes from 51% to 74%, averaged over k = 8 and 16 and both seeds. About half of the failures therefore come from the belief, and half from imagining the return.
- **H3 depends on which error is used.** H3 says "decoded position error" without saying whose position. Slopes below are the rise in the log-odds of failure per 0.01 of error, with bootstrap intervals over episodes.

| Error at the end of the script | Seed 1000 | Seed 1001 |
| --- | --- | --- |
| Object position | 0.05 (−0.06 to 0.13) | 0.17 (0.05 to 0.28) |
| Gap between agent and object | 0.36 (0.27 to 0.46) | 0.42 (0.34 to 0.51) |

The task depends on the gap, and the model also misjudges its own position, which the object error leaves out. H3 therefore uses the gap error (decided Jan 1, 2027, before any main run).

## Frozen code and episodes

- `frozen.json` lists the SHA-256 hash of every file used for training, planning and analysis. It also holds the training settings, the seeds, the evaluation settings, library versions, and hashes of the evaluation episodes themselves.
- `py -3.11 freeze.py check` compares the current files and episodes with that record.
- `run_main.py` runs the main experiment. It will not start unless this document is signed and that check passes, and it analyses nothing until all 30 models are finished.
- No analysis code will be changed after main results are seen without being listed under Deviations.

| File | SHA-256, line endings normalised to LF |
| --- | --- |
| `frozen.json` | `c1f9827b4c71b2c53dd13de59e5c34afdd5224ebdf0f7384925ed196efa2adf6` |
| `analysis.py` | `4b61dc117c1458e93fbccbdcdd307927774f63c1adeddd1726325313b4a6f1ff` |
| `planning_eval.py` | `5321ab722bca5e731d221df94efdcbab0ccff3c81e9aee883e2fa750ac85af51` |
| `train.py` | `7becadd1141dc013d6044364eb0fbfeda59fa1b1a3132621f870de609f80f858` |
| `run_main.py` | `393c69041cf301ea8be95cf1d7291fc872ab16dc32871fc4fc5d047983824039` |

`frozen.json` covers every other file, so its own hash pins the whole set.

## Deviations

None yet.

## Sign-off

Frozen by: Shivam Sharma  Date and time: Jan 1, 2027, 17:42 IST
