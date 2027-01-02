# Results: permanence under action

Main experiment, run Jan 1 to 2, 2027: six variants, five seeds each (2000 to 2004). The rules were fixed in [PREREGISTRATION.md](PREREGISTRATION.md), signed and made public before any of these models had finished training. All 30 runs completed without a rerun, and the frozen code did not change.

## In short

A small action-conditioned JEPA remembers a hidden object and updates its position when its own actions move it. Its updating is close to that of a network trained on the true positions. **Yet when it must plan its way back to an object it moved, it succeeds in only 34 to 61% of episodes, against 89 to 99% for that network.** An exploratory test suggests why: its internal state holds the position precisely, but much of that precision is lost in what it imagines seeing, and in how that is read.

## Preregistered tests

| Hypothesis | Verdict | Estimate (95% interval) | Rule for support | Holm-corrected p |
| --- | --- | --- | --- | --- |
| **H1.** Remembering exceeds updating (R − U) | **Refuted** | 0.050 (0.006 to 0.093) | Interval above 0.2 | 0.0013 |
| **H2.** Actions help updating, not remembering (gain difference) | **Supported** | 0.931 (0.884 to 0.977) | At least 0.15, interval above 0 | < 0.0001 |
| **H3.** Larger gap errors go with more planning failures (slope) | **Supported** | 0.307 (0.119 to 0.495) | Interval above 0 | 0.011 |

The slope is the rise in the log-odds of failure per 0.01 of error in the distance from agent to object.

**How much weight each verdict carries**

- **H1** was written before any model was trained. The gap between remembering and updating is small, not absent: its interval lies just above 0. That last point was not a preregistered test.
- **H2** was nearly guaranteed by the design. The lid hides the agent, so a model without true actions cannot know whether the object moved. It confirms that the setup works.
- **H3** uses an error measure chosen after the pilot. It shows that the two go together. It does not show that belief errors explain every failure.

**Flagged seed.** Seed 2003 exceeded the readout limit. Without it, every verdict is the same: H1 0.058 (0.005 to 0.112), H2 0.920 (0.866 to 0.974), H3 0.366 (0.224 to 0.507).

### Every seed

| Seed | R | U | R − U | H3 slope | Slope, object position only | Planning failures | Worst readout error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2000 | 1.00 | 0.99 | 0.01 | 0.28 | 0.06 | 36.5% | 0.005 |
| 2001 | 1.00 | 0.92 | 0.08 | 0.31 | 0.07 | 33.8% | 0.007 |
| 2002 | 1.00 | 0.94 | 0.06 | 0.48 | 0.17 | 27.0% | 0.005 |
| 2003 (flagged) | 1.00 | 0.99 | 0.01 | 0.07 | 0.10 | 33.3% | 0.045 |
| 2004 | 1.00 | 0.92 | 0.08 | 0.39 | 0.11 | 27.0% | 0.004 |

Failures are Task B episodes over k = 8, 12 and 16.

## Remembering and updating

Means over five seeds, read from the imagined reveal while the model watches the closed lid. `k` is the number of hidden steps.

| Variant | Task A accuracy, all k | Object gain, k = 8 | k = 12 | k = 16 | k = 30 |
| --- | --- | --- | --- | --- | --- |
| Action-conditioned JEPA | 100% | 0.99 | 0.92 | 0.88 | 0.84 |
| Reconstruction | 100% | 0.90 | 0.87 | 0.85 | 0.82 |
| No-action | 100% | 0.00 | −0.01 | 0.00 | 0.00 |
| Shuffled-action | 100% | 0.01 | 0.00 | 0.00 | 0.00 |
| No reveals | 48 to 49% | 0.00 | 0.00 | 0.00 | 0.00 |
| Supervised tracker | 100% | 0.98 | 0.99 | 0.98 | 0.97 |

Object gain is 1 for perfect updating and 0 for none. Chance on Task A is 50%.

- **Updating fades with time.** The JEPA's gain falls from 0.99 to 0.84 as the object stays hidden longer. The tracker's barely changes. Read from the state by the linear probe, the JEPA's gain falls less, from 0.97 to 0.89.
- **The no-reveal model still holds the memory.** A linear probe on its state finds the right cell every time. It was never trained to predict an open lid after a closed one, so its imagined reveal cannot show this. Even by the probe, it does not update.
- **Task A is at its ceiling.** It shows that models remember, and cannot rank them.

## Planning

Mean success over five seeds, 200 episodes per condition. In Task B the agent must return to the object without shoving it.

| Task B | k = 8 | k = 12 | k = 16 | k = 30 (exploratory) |
| --- | --- | --- | --- | --- |
| **Object was moved** | | | | |
| Action-conditioned JEPA | 61% | 44% | 49% | 34% |
| Reconstruction | 60% | 52% | 51% | 42% |
| Supervised tracker | 99% | 96% | 90% | 89% |
| Snapshot: object where last seen | 0% | 0% | 0% | 0% |
| Best policy with actions but no vision | 97% | 97% | 98% | 97% |
| **Object was not moved** | | | | |
| Action-conditioned JEPA | 85% | 85% | 83% | 81% |
| Reconstruction | 79% | 84% | 80% | 76% |
| Supervised tracker | 100% | 100% | 100% | 100% |
| Snapshot: object where last seen | 100% | 100% | 100% | 100% |
| Best policy with actions but no vision | 51% | 51% | 53% | 54% |

- **The JEPA meets the preregistered description of a usable, updated belief.** It beats the snapshot on moved objects and the no-vision policy on the others.
- **That is a low bar.** On moved objects the no-vision policy does much better than the JEPA. Averaged over both episode types it scores 73 to 75%, and the JEPA does no better.
- **The JEPA mostly fails by stopping short,** in 22 to 34% of episodes. It shoves the object in 4 to 12%.
- **Task A planning** succeeds in every episode for the tracker, the reconstruction model and four of the five JEPA seeds.

### Where the failures come from

*Exploratory: none of this was preregistered, and it was run after the main results were seen.*

> **Correction, Jan 2, 2027.** An earlier version of this section said that most of the JEPA's failures come from an imprecise belief. **That was wrong.** The belief had been read only through the imagined reveal. Read directly from the model's internal state, it is precise enough for nearly every episode.

**First test.** What the model imagines seeing at the end of the hidden script was turned into positions and handed to a planner that uses the true physics. Success on **moved** objects, averaged over k = 8, 12 and 16 and five seeds:

| Plan made with | Action-conditioned JEPA | Reconstruction |
| --- | --- | --- |
| The model's own imagination throughout | 51% | 54% |
| Positions from the imagined reveal, and the true physics | 66% | 81% |
| The same, but told where the **agent** really is | 78% | 76% |
| The same, but told where the **object** really is | 74% | 87% |
| Rise from using the true physics (95% interval) | 15 points (10 to 21) | 27 points (11 to 42) |
| Share of failures left | 69% (62 to 78% by seed) | 42% (31 to 69% by seed) |

**Second test.** The failures left could come from what the model knows, or from how that knowledge is read out. So the same planner was given other readings of the same models:

| Positions read from | JEPA: gap error | JEPA: success | Reconstruction: gap error | Reconstruction: success |
| --- | --- | --- | --- | --- |
| Imagined reveal, original readout | 0.027 | 66% | 0.020 | 81% |
| Imagined reveal, new readout trained on imagined reveals | 0.014 | 91% | 0.012 | 93% |
| Internal state, linear probe saved with the model | 0.014 | 91% | 0.011 | 95% |
| Internal state, larger probe | **0.007** | **99%** (98 to 100) | 0.009 | 96% (95 to 98) |

Gap error is the mean error in the distance from agent to object, on moved objects. The task allows 0.03.

- **The model knows where the object is.** Given its internal state, the planner succeeds in 99% of episodes. That leaves 2% of the original failures.
- **Most of the lost precision is in the reading.** The original readout was trained only on real frames, and it misreads imagined ones. A readout trained on imagined reveals raises success by 25 points (22 to 28). The reveal itself loses a further 8 points or so.
- **Imagining the return trip costs about 15 points.** Part of that may be the same misreading, because the model's plans are scored through the same readout. This has not been separated.
- **Objects that were not moved show the same pattern.** For the JEPA, success rises from 85% with its own imagination to 90% with the true physics, and to 100% with its state read by the larger probe.
- **The tracker is a clean baseline.** Given its own belief and the true physics, it succeeds in 100% of episodes, against 95% with its own imagination.

**What this does not show**

- A probe shows that the information is present, not that the model uses it.
- Both probes and the new readout were trained on true positions of hidden objects, which the model itself never receives. The improvement is a diagnosis, not a fix.
- The split is approximate. Errors from different sources can cancel or add up within an episode.

### H3 and episode type

*Also exploratory.* Moved episodes have larger errors and also fail more, which alone would produce a slope.

| Slope of failure on gap error | Action-conditioned JEPA | Reconstruction |
| --- | --- | --- |
| As preregistered | 0.307 (0.119 to 0.495) | 0.440 (0.184 to 0.696) |
| Allowing for episode type | 0.228 (0.032 to 0.425) | 0.405 (0.150 to 0.661) |
| Moved episodes only | 0.258 (−0.030 to 0.546) | 0.392 (0.106 to 0.679) |
| Not-moved episodes only | 0.124 (0.031 to 0.217) | 0.452 (0.215 to 0.689) |

- **The verdict on H3 stands, but the link is weaker than it looked.** Within the JEPA's moved episodes alone, the interval includes zero, mostly because of seed 2003.
- H3's error is read from the imagined reveal. So it links failure to errors in what the model *imagines seeing*, not to errors in what it knows.

### Seed 2003

The encoder of this seed partly lost the agent's vertical position. Its readout error there is 0.045, against 0.004 to 0.007 in the other seeds. It remembers the right cell every time, but succeeds in only 1 to 3% of Task A planning episodes, most likely because it cannot tell where it is steering. The no-action and shuffled-action models with the same seed show a similar loss. This was examined after the results were seen.

## Limits

- Coloured discs in a small 2D world, and models of 3 to 5 million parameters. Nothing here shows how large video models behave.
- Five seeds, and one of them has a faulty encoder.
- H3 and the planning analysis were shaped by the pilot, as the preregistration discloses.
- The planner's settings were tuned for true dynamics, not for a learned model.
- No model designed by others has been tested successfully. We tried LeWorldModel's published design, retrained on our tasks, but could not train it well enough for a fair test. See [LEWM_CHECK.md](LEWM_CHECK.md).

## Reproducing this

| File | Contents |
| --- | --- |
| [results/main_analysis.json](results/main_analysis.json) | The preregistered tests |
| [results/main_planning.json](results/main_planning.json) | Every planning episode |
| [results/failure_source.json](results/failure_source.json) | The exploratory test of where failures come from |
| [results/belief_checks.json](results/belief_checks.json) | The second test, the tracker baseline and the H3 slopes by episode type |
| `runs/main/` | Scores and training logs for all 30 models |

```
python analysis.py        # applies the rules to the saved scores
python freeze.py check    # confirms the code matches what was frozen
```

The 30 trained main models are not in the repository because of their size (about 410 MB). `run_main.py` trains them again and repeats the planning, which took about 14 hours on an RTX 4050 laptop GPU.
