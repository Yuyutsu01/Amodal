"""Plan with trained models and test H3.

    py -3.11 planning_eval.py ac-1000 ac-1001 --out results/pilot_planning.json

Every model faces the same episodes. H3 uses Task B with k = 8, 12 and 16; planning at k = 30 goes
beyond the hidden durations seen in training and is exploratory. Its error is the gap error; the
slope for the object's position alone is reported next to it.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from permanence.corridor import CorridorTask
from permanence.drawer import DrawerTask
from permanence.metrics import failure_slope
from permanence.model_planner import plan_with_model
from permanence.policies import plan_corridor
from pilot_gate import load

DRAWER_KS, CORRIDOR_KS, H3_KS, SEED = (1, 4, 8, 16, 30), (8, 12, 16, 30), (8, 12, 16), 20_000


def by_type(success, moved):
    return dict(moved=round(float(success[moved].mean()), 3), not_moved=round(float(success[~moved].mean()), 3))


def h3_summary(episodes):
    use = [e for e in episodes if e["k"] in H3_KS]
    join = lambda name: np.concatenate([e[name] for e in use])
    failed, k = ~join("success").astype(bool), np.concatenate([[e["k"]] * len(e["success"]) for e in use])
    rate = float(failed.mean())
    return dict(failure_rate=round(rate, 4), testable=0.05 <= rate <= 0.95, slope=failure_slope(failed, join("gap_error"), k),
                object_slope=failure_slope(failed, join("error"), k))


def score(run, n):
    model, heads, _ = load(run)
    drawer, corridor, episodes = [], [], []
    for k in DRAWER_KS:
        r = plan_with_model(model, heads["reveal"], DrawerTask(n, k, SEED + k), np.random.default_rng(k), "cuda")
        drawer.append(dict(k=k, success=round(float(r["success"].mean()), 3)))
    for k in CORRIDOR_KS:
        task = CorridorTask(n, k, SEED + k)
        r = plan_with_model(model, heads["reveal"], task, np.random.default_rng(k), "cuda")
        gap = task.xo - task.xa - 0.095
        shove = task.xo - task.xo_before_return
        corridor.append(dict(k=k, success=by_type(r["success"], task.moved), error=round(float(r["error"].mean()), 4),
                             stopped_short=round(float((gap > 0.03).mean()), 3), shoved=round(float((shove > 0.03).mean()), 3)))
        episodes.append(dict(k=k, success=r["success"].tolist(), moved=task.moved.tolist(), error=r["error"].round(5).tolist(),
                             gap_error=r["gap_error"].round(5).tolist()))
    return dict(run=Path(run).name, drawer=drawer, corridor=corridor, h3=h3_summary(episodes), episodes=episodes)


def references(n):
    out = []
    for k in CORRIDOR_KS:
        row = dict(k=k)
        for belief in ("oracle", "snapshot"):
            task = CorridorTask(n, k, SEED + k)
            row[belief] = by_type(plan_corridor(task, belief, np.random.default_rng(k)), task.moved)
        out.append(row)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+", help="names such as ac-1000")
    p.add_argument("--runs", default="runs")
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    start, results = time.time(), []
    for name in a.models:
        r = score(f"{a.runs}/{name}", a.episodes)
        results.append(r)
        print(f"{name}\n  A success " + "  ".join(f"k={d['k']}: {d['success']}" for d in r["drawer"]))
        for c in r["corridor"]:
            print(f"  B k={c['k']:<3}", {x: v for x, v in c.items() if x != "k"})
        print("  H3", {x: round(v, 4) if isinstance(v, float) else v for x, v in r["h3"].items()}, flush=True)
    refs = references(a.episodes)
    for r in refs:
        print("reference", r)
    Path(a.out).parent.mkdir(exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(episodes=a.episodes, models=results, references=refs), indent=1))
    print(f"{time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
