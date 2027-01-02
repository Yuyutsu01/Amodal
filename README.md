# Amodal

**Permanence under action in JEPA world models.** If an agent pushes an object where it can't see it, does its world model know where the object ended up?

![Example episodes of both tasks](results/episodes.png)

*Blue is the agent, red is the object, grey is the lid. Top two rows: Task A, where the model must remember which cell holds the object. Bottom two rows: Task B, where the agent moves under the lid and may or may not push the object.*

## The question

Knowing where a hidden object is takes two separate abilities:

- **Remembering** where it was last seen.
- **Updating** that position when your own actions move it out of sight.

Most work on object permanence in video world models tests the first, with a passive viewer. This project measures both, separately, in a small **action-conditioned JEPA** (a model that learns by predicting its own embeddings of future frames, given the actions).

## Status

| Phase | State |
| --- | --- |
| 1. Environment, leak checks, oracle, planner | Done, all checks passed |
| 2. Pilot: two models, two seeds | Done, all checks passed |
| 3. Main runs: six variants, five seeds | **Done.** See [RESULTS.md](RESULTS.md) |
| 4. LeWorldModel's published design, retrained on our tasks, as an outside check | Tried; **inconclusive**. See [LEWM_CHECK.md](LEWM_CHECK.md) |

The hypotheses and decision rules are in [PREREGISTRATION.md](PREREGISTRATION.md). It was informed by the pilot, says so at the top, and was **signed before any main run**. The full design is in the [implementation plan](<Permanence under action — implementation plan (revised).md>).

## Results

Five seeds per model, tested with rules that were fixed and made public in advance. Full tables and caveats are in [RESULTS.md](RESULTS.md).

| Hypothesis | Verdict |
| --- | --- |
| H1. Remembering clearly exceeds updating | **Refuted** |
| H2. Actions help updating, not remembering | **Supported**, but nearly guaranteed by the design |
| H3. Errors in the decoded belief go with planning failures | **Supported** |

| Mean over five seeds | Action-conditioned JEPA | Supervised tracker (ceiling) |
| --- | --- | --- |
| Remembering: Task A accuracy | 100% | 100% |
| Updating: object gain, 8 to 30 hidden steps | 0.99 falling to 0.84 | 0.97 to 0.99 |
| Planning: returns to an object it moved | 34 to 61% | 89 to 99% |
| Planning: returns to an object it did not move | 81 to 85% | 100% |

**The model knows where the object went, but loses precision when it imagines seeing it.** In an exploratory test, a planner with the true physics succeeds in 66% of episodes with moved objects when it uses the model's imagined view, and in 99% when it reads the model's internal state directly. (An earlier version of this page blamed an imprecise belief. That was wrong.) On moved objects it even does worse than a policy that uses no vision at all (97%), though that policy manages only 51 to 54% when the object did not move.

## The two tasks

Every episode starts with six frames in which the object is visible. Then a lid closes for `k` steps.

| | Task A: two-cell drawer | Task B: push, retreat, return |
| --- | --- | --- |
| Tests | Remembering | Updating |
| While hidden | Nothing moves | The agent advances, then backs off. In half the episodes it pushes the object |
| Under the lid | The object | The object **and** the agent |
| Then the agent must | Enter the cell that holds the object | Return to the object without shoving it |
| Without vision | 50% | About 97% if the object moved, 51 to 54% if not |

**Always report the two Task B episode types separately.** A policy with no vision scores about 75% overall, so a single number is misleading.

### How the belief is read

The lid state is an input to the model's prediction head. That lets us ask, at any moment, "what would you see if the lid opened now?" A small readout, trained only on real frames where the object is visible, turns that **imagined reveal** into a position. A linear probe on the model's internal state is the second reading.

Task B is scored by fitting the decoded object position on four quantities: the object's start, the agent's start, the object's hidden travel and the agent's hidden travel. The coefficient on the object's travel is the **object gain**.

## The models

All six share one small trunk: a CNN encoder that sees one frame at a time, and a recurrent predictor that carries the belief.

| `--variant` | What it is | Why it is here |
| --- | --- | --- |
| `ac` | Action-conditioned JEPA | The model under test |
| `no-action` | Actions always zero | Do actions matter? |
| `shuffled-action` | Actions from another episode | Does any extra input help? |
| `no-reveal` | Never rewarded for predicting the reopened lid | Does the training data explain the result? |
| `reconstruction` | Learns from pixels through a decoder | Does a decoder help? |
| `tracker` | Trained on true positions | The ceiling |

## Getting started

Developed on Windows 11 with Python 3.11, PyTorch 2.5.1 (CUDA 12.1) and NumPy 2.4.6. Install PyTorch for your system from [pytorch.org](https://pytorch.org/get-started/locally/) first, then:

```
git clone https://github.com/Yuyutsu01/Amodal.git
cd Amodal
pip install -r requirements.txt
```

On Windows, replace `python` with `py -3.11` if you have several versions installed.

**Check the environment** (under a minute each, no GPU needed for the first):

```
python phase1_gate.py
python -m pytest -q
python show_episodes.py
```

**Re-score the pilot** from the trained models in `runs/` (needs an NVIDIA GPU):

```
python pilot_gate.py --seeds 1000 1001
```

**Check the main results** from the saved scores (seconds, no GPU needed):

```
python analysis.py
```

**Plan with the pilot models** (about 15 minutes):

```
python planning_eval.py ac-1000 ac-1001 --out results/pilot_planning.json
```

**Train a model.** One run took 15 to 30 minutes on a 6 GB RTX 4050 laptop GPU. Don't run two at once on 6 GB.

```
python train.py --variant ac --seed 1 --out runs/tuning
```

Each run writes a checkpoint (`.pt`) and its scores (`.json`). Two models with the same seed train on the same episodes, so they can be compared seed by seed. Seeds 2000 to 2004 were used for the main runs.

## What is where

| Path | Contents |
| --- | --- |
| `permanence/drawer.py`, `corridor.py` | Tasks A and B |
| `permanence/render.py`, `torch_render.py` | 64 × 64 renderer, and a GPU copy that matches it bit for bit |
| `permanence/planner.py`, `policies.py` | Planner (cross-entropy method) and the reference beliefs it is tested with |
| `permanence/model_planner.py` | Planning with a trained model's belief |
| `permanence/leakchecks.py` | Checks that hidden state never leaks into the frames |
| `permanence/data.py`, `models.py` | Training episodes; the trunk and its six variants |
| `permanence/probes.py`, `metrics.py` | Decoding beliefs and scoring them |
| `train.py` | Trains one variant |
| `planning_eval.py` | Planning success and the H3 test |
| `analysis.py` | Applies the preregistered decision rules |
| `failure_source.py`, `belief_checks.py` | Exploratory: where do planning failures come from? The second corrects how the first was read |
| `freeze.py`, `frozen.json` | Hashes of the frozen code and evaluation episodes, and a check against them |
| `run_main.py` | Runs the main experiment. It won't start until the preregistration is signed |
| `phase1_gate.py`, `pilot_gate.py` | Pass or fail checks that end phases 1 and 2 |
| `results/`, `runs/` | Gate outputs and analyses; pilot models; logs and scores for every run |
| `lewm.py`, `train_lewm.py`, `lewm_eval.py` | Exploratory: the LeWorldModel check |
| `third_party/lewm/` | LeWorldModel's model code, unchanged, from [lucas-maes/le-wm](https://github.com/lucas-maes/le-wm) at commit `8edfeb3` (MIT) |
| `tests/` | 177 tests |

## Design choices worth knowing

- **The lid in Task B covers the agent too.** If the agent stayed visible, its position would reveal the object's.
- **The agent backs off after pushing.** Otherwise a model could score well by tracking only its own body.
- **Both start positions are in the gain fit.** Without them, a model that always guessed the same spot scored a perfect 1.0.
- **Training episodes end with a reveal.** If the lid never reopened, nothing would reward a model for remembering.
- **The second hypothesis, that actions help updating, is nearly guaranteed by the design.** It is a check on the setup, not a discovery.

## Limits

These are coloured discs in a small 2D world, with models of 3 to 5 million parameters. Nothing here shows how large video models such as V-JEPA 2-AC behave.

## Related work

The closest papers are [Tracking Is Not Permanence](https://arxiv.org/abs/2610.07355), which studies hidden objects in a passive video model, and [Knowing Without Expecting](https://arxiv.org/abs/2612.44217), which separates retaining a belief from updating it. The [implementation plan](<Permanence under action — implementation plan (revised).md>) has the full list and what each one leaves open.

## License

[MIT](LICENSE)
