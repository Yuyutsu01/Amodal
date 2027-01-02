# Outside check: LeWorldModel's design on our tasks

Written on Jan 2, 2027, before any LeWorldModel model was trained here. **Exploratory**: it is not part of the signed [preregistration](PREREGISTRATION.md) and cannot change those verdicts.

## Outcome: inconclusive

**LeWorldModel's design could not be trained on our tasks to a standard that allows a fair test**, so no real seeds were run and its planning was not tested. Seven models were trained on one spare seed. None could read the agent's position in the drawer task, even in plain view.

| Trial (seed 1000) | Steps | Learning rate | Regulariser | Worst readout error (limit 0.015) | Task A accuracy | Task B gain, k = 8, 12, 16, 30 |
| --- | --- | --- | --- | --- | --- | --- |
| 1. Long | 16,000 | 5e-5 | 0.09 | 0.070 | 100% | 0.82, 0.84, 0.71, 0.68 |
| 1. Short | 16,000 | 5e-5 | 0.09 | 0.097 | 51 to 52% | 0.05, 0.03, 0.03, 0.01 |
| 2. Long | 4,000 | 2e-4 | 0.09 | 0.127 | 48 to 52% | 0.72, 0.57, 0.50, 0.39 |
| 2. Long | 4,000 | 5e-4 | 0.09 | 0.128 | 48 to 52% | 0.78, 0.60, 0.48, 0.40 |
| 3. Long | 4,000 | 2e-4 | 0.54 | 0.128 | 48 to 52% | 0.95, 0.91, 0.67, 0.57 |
| 3. Long | 4,000 | 2e-4 | 1.26 | 0.129 | 48 to 52% | 0.64, 0.69, 0.54, 0.50 |
| 4. Long | 16,000 | 5e-5 | 0.54 | 0.056 | 100% | 0.91, 0.89, 0.76, 0.76 |

- **A hint, not a finding:** both full-length long models remembered every time and updated. That is one seed, with encoders that fail our own standard.
- **The short version's memory was not tested fairly.** Its readout could not tell which cell a visible object was in.
- **This is not a verdict on LeWorldModel.** We used smaller images and batches, far less training and a different loss balance from its authors.

Everything below was written as the check went along.

## Question

Our models share one design, which we built. Does a JEPA designed by others also remember a hidden object, update its position, and then fall short when planning?

## What is tested

The authors' model code, unchanged, trained from scratch on our episodes. The **released weights are not tested**: they have no lid signal and come from other environments.

| Version | Memory | Why |
| --- | --- | --- |
| Short | 3 steps, as published | What the published design does |
| Long | 35 steps, a whole episode | Whether the approach works once it can see far enough back |

## Differences from the published setup

- Images are 64 pixels with patches of 8, not 224 with patches of 14. Batches hold 32 episodes, not 128 clips.
- The lid signal is added to the action.
- Training uses our episodes, with our extra weight on the reveal. Without that, our own model could not show what it remembered.
- The regulariser is applied to one open frame and the reveal of each episode. Half of the hidden frames are the same image, which no regulariser should spread out.
- There is no training on its own imagined frames, as published. Our models had some.

## What I expect

1. **Short:** remembers when the lid has been closed for 1 step, and is at chance on Task A (45 to 55%) with a Task B gain near 0 from k = 8. This is a limit of the design, not a discovery.
2. **Long:** Task A accuracy of at least 95%, and a Task B gain of at least 0.5 at k = 8, 12 and 16.
3. **Long, planning:** success on moved objects above the snapshot's 0% and below the tracker's 90 to 99%.

If the long version misses 2, and its readout on visible frames is also poor (any coordinate worse than 0.015), training failed, and the check says nothing about memory.

## Procedure

1. Train one spare seed (1000) of each version. Use it to settle the learning rate and number of steps.
2. Fix those settings here, with the reason for any change.
3. Train seeds 2000 to 2004 of each version, and report all of them.

## Settings log

- Start: 16,000 steps, batch 32, learning rate 5e-5, regulariser weight 0.09 (the last two as published).
- **Trial 1, seed 1000, starting settings (Jan 2, 2027). Not accepted: the encoders are faulty.**
  - Long: Task A accuracy 100% at every k; Task B gain 0.82, 0.84, 0.71 and 0.68 at k = 8, 12, 16 and 30.
  - Short: Task A accuracy 51 to 52% at every k, **including k = 1, where I expected it to remember**; Task B gain 0.01 to 0.05.
  - Worst readout error on visible frames: 0.070 (long) and 0.097 (short), against a limit of 0.015. In the drawer task, both encoders largely lost the agent's position: a fresh linear readout still misses by about 0.1. The short model's readout also cannot tell which cell a *visible* object is in, so its k = 1 score says nothing about memory.
  - Next: the long version for 4,000 steps at learning rates 2e-4 and 5e-4 (our own models used 5e-4). The choice will rest on the readout error on visible frames, not on memory, updating or planning.
- **Trial 2, learning rate, long version, 4,000 steps. No help.** Worst readout error on visible frames: 0.127 at 2e-4 and 0.128 at 5e-4.
- **Trial 3, regulariser weight, otherwise the same as the 2e-4 run.** Reason: our loss adds three prediction terms and counts the reveal five times, and the regulariser sees about 62 frames, not 128. This makes it 6 to 14 times weaker relative to prediction than published, depending on whether the extra reveal weight is counted. Weights to try: 0.54 and 1.26, which restore the published balance under each count. Same selection rule: readout error on visible frames only.
  - **Result: no help.** Worst readout error on visible frames: 0.128 (weight 0.54) and 0.129 (1.26), against 0.127 at 0.09. In the drawer task, neither encoder keeps the agent's position or which cell a visible object is in. **Tuning stopped here.**
- **Diagnostic: can this encoder see what it loses?** Yes. Trained directly on true positions for 1,500 steps (about a minute), LeWorldModel's encoder reads every coordinate to within 0.006 in both tasks. So image size, patch size, model size and our wiring are not the cause: with this objective and training length, the model does not keep the information. With the published batch normalisation the worst error is 0.013 using batch statistics but 0.051 using the running averages that scoring relies on, which is a second, smaller source of error.
- **Trial 4, the last one (rule written before it ran).** Long version, seed 1000, 16,000 steps, learning rate 5e-5 (published), regulariser weight 0.54. Reason: trials 2 and 3 stopped at 4,000 steps, and in trial 1 the readout only began improving at about 3,500.
  - **If every coordinate reads to within 0.015 on visible frames:** these settings are fixed for both versions, and seeds 2000 to 2004 are trained.
  - **If not:** no more tuning. The check is reported as inconclusive, with every trial listed.
  - **Result: failed.** Worst readout error 0.056. In the drawer task, a fresh linear readout still misses the agent by 0.09 and 0.12. Following the rule, tuning ended here and the check is inconclusive.
