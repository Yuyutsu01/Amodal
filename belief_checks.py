"""Three extra checks on the claim that an imprecise belief causes most planning failures.

    py -3.11 belief_checks.py

Exploratory, and written after the main results were seen. Needs runs/main/*.pt.
Takes about 25 minutes on a 6 GB laptop GPU, most of it training probes.

1. Precision. The gap error of each model, and the H3 slope once episode type is allowed for.
   Moved episodes have larger errors and fail more, which alone would produce a slope.
2. Another reading. failure_source.py reads the belief from the imagined reveal, so an error in
   imagining the reveal counts as belief error. Here the recurrent state is read directly, by the
   linear probe saved with each model and by a larger probe trained now on fresh episodes.
   Decided before running: if either state reading plans better than the reveal reading (interval
   of the paired difference above 0), part of the failure share belongs to the reveal step, and the
   share is restated with the better reading.
   Added after seeing the gap errors of one seed: a larger probe on the imagined reveal. If it is
   precise too, the reveal holds the position and the saved readout misreads it.
3. Baseline. The same split of failures for the supervised tracker.

Episodes and planner are those of failure_source.py.
"""
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from analysis import SEEDS, interval
from failure_source import plan_from_belief
from permanence.corridor import TOL, CorridorTask
from permanence.metrics import failure_slope
from planning_eval import H3_KS, SEED

MODELS = ("ac", "reconstruction", "tracker")
OUT = Path("results/belief_checks.json")


def _pool(episodes):
    use = [e for e in episodes if e["k"] in H3_KS]
    join = lambda name: np.concatenate([np.asarray(e[name]) for e in use])
    k = np.concatenate([[e["k"]] * len(e["success"]) for e in use])
    return join("gap_error").astype(float), ~join("success").astype(bool), join("moved").astype(bool), k


def slopes(episodes):
    """H3's slope, and the same within episode type."""
    gap, failed, moved, k = _pool(episodes)
    return {"preregistered": failure_slope(failed, gap, k),
            "allowing for type": failure_slope(failed, gap, 2 * k + moved),  # one intercept per k and type
            "moved only": failure_slope(failed[moved], gap[moved], k[moved]),
            "not moved only": failure_slope(failed[~moved], gap[~moved], k[~moved])}


def gap_table(episodes):
    """Mean gap error, and the share of episodes in which it exceeds the task's tolerance."""
    rows = {"moved": [], "not_moved": []}
    for e in episodes:
        if e["k"] not in H3_KS:
            continue
        gap, moved = np.asarray(e["gap_error"]), np.asarray(e["moved"], bool)
        for kind, m in (("moved", moved), ("not_moved", ~moved)):
            rows[kind].append((gap[m].mean(), (gap[m] > TOL).mean()))
    return {kind: dict(zip(("mean", "over_tolerance"), np.mean(r, 0).tolist())) for kind, r in rows.items()}


def fit_probe(sample, inputs, steps, device, seed=0):
    """A two-layer probe. sample() gives (features, positions)."""
    with torch.random.fork_rng(devices=[] if device == "cpu" else [0]):
        torch.manual_seed(seed)
        probe = torch.nn.Sequential(torch.nn.Linear(inputs, 512), torch.nn.SiLU(), torch.nn.Linear(512, 512),
                                    torch.nn.SiLU(), torch.nn.Linear(512, 4)).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=0.1)
    for _ in range(steps):
        h, truth = sample()
        loss = (probe(h) - truth).pow(2).mean() * 100
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
    return probe.eval()


def read_beliefs(run, episodes, probe_steps=2000):
    """Each reading of the belief, as {(reading, k): (agent x, object x)}, with its gap errors."""
    from permanence.data import sample_batch, sample_reveal
    from permanence.model_planner import Belief
    from permanence.models import EMBED, STATE
    from pilot_gate import load
    from train import to_device
    model, heads, _ = load(f"runs/main/{run}")
    readings = {"own": None}
    if not model.is_tracker:
        rng = np.random.default_rng([99, int(run.rsplit("-", 1)[1])])  # a stream no other script uses

        @torch.no_grad()
        def states(reveal=False):
            frames, index, action, _, truth = to_device(sample_batch(rng, 128, sample_reveal(rng)), "cuda")
            imagine = torch.as_tensor(rng.random(128) < 0.5, device="cuda")  # as in training
            h = model.roll(model.encode(frames)[index], action, imagine)
            x = open_lid(h) if reveal else h
            return x.reshape(-1, x.shape[-1]).float(), truth[:, 1:].reshape(-1, 4)

        open_lid = lambda h: model.predict(h, torch.ones(h.shape[:-1], dtype=torch.bool, device="cuda"))
        refit = fit_probe(lambda: states(reveal=True), EMBED, probe_steps, "cuda")
        readings.update({"state, linear probe": heads["state"], "state, larger probe": fit_probe(states, STATE, probe_steps, "cuda"),
                         "reveal, larger probe": lambda h: refit(open_lid(h).float())})
    out = {}
    for e in episodes:
        task = CorridorTask(len(e["success"]), e["k"], SEED + e["k"])
        belief = Belief(model, heads["reveal"], task, "cuda")
        for name, head in readings.items():
            with torch.no_grad():
                d = (belief.read() if head is None else head(belief.h.float()).cpu()).numpy().astype(float)
            gap = np.abs((d[:, 2] - d[:, 0]) - (task.xo - task.xa))
            if head is None:
                assert np.allclose(gap, e["gap_error"], atol=1e-3) and (task.moved == e["moved"]).all()
            out[name, e["k"]] = dict(xa=d[:, 0], xo=d[:, 2], moved=task.moved, true_xa=task.xa.copy(), true_xo=task.xo.copy(),
                                     gap=(float(gap[task.moved].mean()), float(gap[~task.moved].mean())))
    return out


def plan(job):
    """Success (moved, not moved) of a true-physics plan made from one reading."""
    key, k, xa, xo, moved = job
    ok = plan_from_belief(CorridorTask(len(xa), k, SEED + k), xa, xo, np.random.default_rng(k))
    return key, (float(ok[moved].mean()), float(ok[~moved].mean()))


def main():
    start = time.time()
    saved = {m["run"]: m["episodes"] for m in json.loads(Path("results/main_planning.json").read_text())["models"]}
    out = dict(ks=H3_KS, precision={}, split={})

    print("1. Precision, k = 8 to 16")
    for v in MODELS:
        tables = [gap_table(saved[f"{v}-{s}"]) for s in SEEDS]
        row = {f"{kind} {x}": interval([t[kind][x] for t in tables]) for kind in ("moved", "not_moved") for x in ("mean", "over_tolerance")}
        if v != "tracker":  # the tracker almost never misses, so its slope means nothing
            by_seed = [slopes(saved[f"{v}-{s}"]) for s in SEEDS]
            row["slopes"] = {n: dict(interval=interval([b[n] for b in by_seed]), seeds=[b[n] for b in by_seed]) for n in by_seed[0]}
        out["precision"][v] = row
        print(v, json.dumps(row, default=float))

    jobs, gaps = [], {}
    readers = ProcessPoolExecutor(3)  # three small models at a time fit easily on the GPU
    beliefs = {(v, s): readers.submit(read_beliefs, f"{v}-{s}", [e for e in saved[f"{v}-{s}"] if e["k"] in H3_KS])
               for v in MODELS for s in SEEDS}
    for v in MODELS:
        for s in SEEDS:
            for (name, k), b in beliefs[v, s].result().items():
                gaps.setdefault((v, name, s), []).append(b["gap"])
                jobs.append(((v, name, s), k, b["xa"], b["xo"], b["moved"]))
                if v == "tracker":
                    jobs.append(((v, "own, true agent", s), k, b["true_xa"], b["xo"], b["moved"]))
                    jobs.append(((v, "own, true object", s), k, b["xa"], b["true_xo"], b["moved"]))
            print(f"read {v}-{s}  {time.time() - start:.0f} s", flush=True)
    readers.shutdown()
    done = {}
    with ProcessPoolExecutor(6) as pool:
        for key, result in pool.map(plan, jobs):
            done.setdefault(key, []).append(result)
    print(f"planned  {time.time() - start:.0f} s")

    for v in MODELS:
        names = list(dict.fromkeys(n for (w, n, _) in done if w == v))
        out["split"][v] = {}
        for i, kind in enumerate(("moved", "not_moved")):
            model = np.array([np.mean([np.array(e["success"])[np.array(e["moved"]) == (i == 0)].mean()
                                       for e in saved[f"{v}-{s}"] if e["k"] in H3_KS]) for s in SEEDS])
            get = {n: np.array([np.mean(done[v, n, s], 0)[i] for s in SEEDS]) for n in names}
            rows = {"model": dict(success=interval(model), seeds=model.tolist())}
            for n in names:
                rows[n] = dict(success=interval(get[n]), seeds=get[n].tolist(), against_own_reading=interval(get[n] - get["own"]) if n != "own" else None,
                               share_of_failures_left=float((1 - get[n]).mean() / (1 - model).mean()) if model.mean() < 1 else None,
                               gap_error=float(np.mean([np.mean(gaps[v, n, s], 0)[i] for s in SEEDS])) if (v, n, SEEDS[0]) in gaps else None)
            out["split"][v][kind] = rows
            print(f"\n{v}, {kind}")
            for n, r in rows.items():
                print(f"  {n:18}", {a: np.round(b, 3).tolist() for a, b in r.items() if b is not None})
    OUT.write_text(json.dumps(out, indent=1, default=float))
    print(f"{time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
