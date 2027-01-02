"""Where do Task B planning failures come from: the belief, or imagining the return trip?

    py -3.11 failure_source.py

Exploratory; not part of the preregistered tests. Each model's decoded belief at the end of the
script is handed to a planner that uses the true physics. Failures that remain come from the
belief. Failures that disappear came from the model's imagined return. Episodes are the ones in
results/main_planning.json, so the model's own success is read from there. Needs runs/main/*.pt.

The belief here is read from the imagined reveal, so "from the belief" includes errors made in imagining
or reading that reveal. belief_checks.py shows that these, not the model's state, are the larger part.
"""
import json
from pathlib import Path

import numpy as np

from analysis import SEEDS, interval
from permanence.corridor import CONTACT, CorridorTask, push
from permanence.policies import _replan_to_the_end, _wait_for_control
from planning_eval import H3_KS, SEED

PLANS = ("model", "belief, true physics", "believed object, true agent", "believed agent, true object")


def plan_from_belief(task, xa, xo, rng):
    """Return to the object, believing the agent is at xa and the object at xo."""
    _wait_for_control(task)
    xa = np.array(xa, float)
    before = np.maximum(np.array(xo, float), xa + CONTACT)
    state = [xa, before.copy()]

    def cost(actions):
        a, o = (np.repeat(s[:, None], actions.shape[1], 1) for s in state)
        for t in range(actions.shape[2]):
            a, o = push(a, o, actions[:, :, t, 0])
        return (o - CONTACT - a) + (o - before[:, None])

    def track(action):
        state[:] = push(*state, action[:, 0])

    return _replan_to_the_end(task, 1, cost, rng, track)


def compare(run, episodes):
    """Success by plan and episode type for one model, averaged over k."""
    from permanence.model_planner import Belief
    from pilot_gate import load
    model, heads, _ = load(f"runs/main/{run}")
    rows = {p: [] for p in PLANS}
    for e in episodes:
        make = lambda: CorridorTask(len(e["success"]), e["k"], SEED + e["k"])
        task = make()
        d = Belief(model, heads["reveal"], task, "cuda").read().numpy().astype(float)
        gap = np.abs((d[:, 2] - d[:, 0]) - (task.xo - task.xa))
        assert np.allclose(gap, e["gap_error"], atol=1e-3) and (task.moved == e["moved"]).all()
        beliefs = dict(zip(PLANS[1:], ((d[:, 0], d[:, 2]), (task.xa, d[:, 2]), (d[:, 0], task.xo))))
        for plan in PLANS:
            ok = np.array(e["success"]) if plan == "model" else plan_from_belief(make(), *beliefs[plan], np.random.default_rng(e["k"]))
            rows[plan].append((ok[task.moved].mean(), ok[~task.moved].mean()))
    return {p: dict(zip(("moved", "not_moved"), np.mean(r, 0).tolist())) for p, r in rows.items()}


def main():
    saved = {m["run"]: m["episodes"] for m in json.loads(Path("results/main_planning.json").read_text())["models"]}
    out = {}
    for variant in ("ac", "reconstruction"):
        seeds = {s: compare(f"{variant}-{s}", [e for e in saved[f"{variant}-{s}"] if e["k"] in H3_KS]) for s in SEEDS}
        summary = {}
        for kind in ("moved", "not_moved"):
            get = lambda plan: np.array([seeds[s][plan][kind] for s in SEEDS])
            own, fixed = get("model"), get(PLANS[1])
            summary[kind] = dict({p: interval(get(p)) for p in PLANS}, rise=interval(fixed - own),
                                 share_from_belief=float((1 - fixed).mean() / (1 - own).mean()))
            print(f"\n{variant}, object {kind.replace('_', ' ')}")
            for p in PLANS:
                print(f"  {p:30} {get(p).mean():.3f}  {np.round(get(p), 2).tolist()}")
            r = summary[kind]["rise"]
            print(f"  rise with true physics {r[0]:.3f} ({r[1]:.3f} to {r[2]:.3f}); failures left: {summary[kind]['share_from_belief']:.0%}")
        out[variant] = dict(seeds=seeds, summary=summary)
    Path("results/failure_source.json").write_text(json.dumps(dict(ks=H3_KS, **out), indent=1))


if __name__ == "__main__":
    main()
