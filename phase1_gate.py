"""Run every Phase 1 check and write results/phase1_gate.json. Exit code 1 if any fails.

    py -3.11 phase1_gate.py
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from permanence import leakchecks as lc
from permanence.corridor import AGENT_START, CONTACT, GAP, CorridorTask
from permanence.drawer import DrawerTask
from permanence.metrics import position_gains
from permanence.policies import plan_corridor, plan_drawer

DRAWER_KS, CORRIDOR_KS, N = (1, 4, 8, 16, 30), (8, 12, 16, 30), 500


def row(name, value, rule, ok):
    return dict(check=name, value=value, rule=rule, passed=None if ok is None else bool(ok))


def drawer_leaks():
    px = {k: lc.drawer_pixels_differing(DrawerTask, k, N) for k in DRAWER_KS}
    z = lc.cell_balance_z(DrawerTask, 100_000)
    return [row("A: closed-lid pixels that differ between cells", px, "all 0", not any(px.values())),
            row("A: cell balance, z score", round(z, 2), "|z| < 3.3", abs(z) < 3.3),
            row("A: bitwise replay", lc.replays_bitwise(DrawerTask, 8), "true", lc.replays_bitwise(DrawerTask, 8))]


def drawer_policies(k):
    rng = np.random.default_rng(100 + k)
    oracle = DrawerTask(N, k, seed=k)
    o = plan_drawer(oracle, oracle.cell, rng).mean()
    blind = DrawerTask(N, k, seed=k)
    b = plan_drawer(blind, rng.integers(0, 2, N), rng).mean()
    return [row(f"A: oracle success, k={k}", round(float(o), 3), ">= 0.95", o >= 0.95),
            row(f"A: blind success, k={k}", round(float(b), 3), "0.5 +/- 0.074 (3.3 SE)", abs(b - 0.5) < 0.074)]


def corridor_leaks(k):
    px = lc.corridor_pixels_differing(CorridorTask, k, N)
    same = lc.replays_bitwise(CorridorTask, k)
    t = CorridorTask(8000, k, seed=1000 + k)
    gap = t.xo_start - CONTACT - t.xa_start
    ks = max(lc.uniform_ks(t.xa_start, *AGENT_START), lc.uniform_ks(gap, *GAP))
    r = max(abs(np.corrcoef(t.moved, v)[0, 1]) for v in (gap, t.xa_start))
    # Replay the scripts without rendering.
    path = t.xa_start[:, None] + 0.06 * np.cumsum(t.script, 1)
    furthest = np.maximum(path.max(1), t.xa_start)
    xo = np.maximum(t.xo_start, furthest + CONTACT)
    obj, body = xo - t.xo_start, path[:, -1] - t.xa_start
    corr = np.corrcoef(obj, body)[0, 1]
    noise = np.random.default_rng(0).normal(0, 0.02, len(obj))
    beliefs = (("tracks object", xo), ("snapshot", t.xo_start), ("tracks body", path[:, -1]), ("constant guess", 0 * xo + 0.5))
    gains = {s: round(position_gains(p + noise, t.xo_start, t.xa_start, obj, body)["gain"], 2) for s, p in beliefs}
    ok = all(abs(g - (s == "tracks object")) < 0.05 for s, g in gains.items())
    hits = lc.vision_free_hits(furthest - t.xa_start, xo - CONTACT - t.xa_start)
    moved = t.moved[1::2]
    blind = dict(all=round(float(hits.mean()), 3), moved=round(float(hits[moved].mean()), 3),
                 not_moved=round(float(hits[~moved].mean()), 3))
    return [row(f"B: hidden-frame pixels that differ, k={k}", px, "0", px == 0),
            row(f"B: bitwise replay, k={k}", same, "true", same),
            row(f"B: start and gap uniform, worst KS, k={k}", round(ks, 2), "< 1.95", ks < 1.95),
            row(f"B: peek vs moved, worst |r|, k={k}", round(float(r), 3), "< 0.037 (3.3 SE)", r < 0.037),
            row(f"B: object vs agent travel correlation, k={k}", round(float(corr), 2), "report", None),
            row(f"B: object gain of simulated strategies, k={k}", gains, "1 / 0 / 0 / 0, within 0.05", ok),
            row(f"B: best policy with actions but no vision, k={k}", blind, "report", None)]


def corridor_policies(k):
    out = []
    for belief, rule in (("oracle", None), ("snapshot", "moved"), ("body", "not_moved")):
        t = CorridorTask(N, k, seed=k)
        s = plan_corridor(t, belief, np.random.default_rng(k))
        v = dict(moved=round(float(s[t.moved].mean()), 3), not_moved=round(float(s[~t.moved].mean()), 3))
        if rule is None:
            out.append(row(f"B: oracle success, k={k}", v, "both >= 0.90", min(v.values()) >= 0.90))
        else:
            out.append(row(f"B: {belief} success, k={k}", v, f"{rule} <= 0.05", v[rule] <= 0.05))
    return out


def main():
    start = time.time()
    jobs = [(drawer_leaks,)] + [(drawer_policies, k) for k in DRAWER_KS]
    jobs += [(corridor_leaks, k) for k in CORRIDOR_KS] + [(corridor_policies, k) for k in CORRIDOR_KS]
    with ProcessPoolExecutor(4) as pool:
        rows = [r for f in [pool.submit(*j) for j in jobs] for r in f.result()]
    for r in rows:
        mark = {True: "PASS", False: "FAIL", None: "info"}[r["passed"]]
        print(f"{mark}  {r['check']}: {r['value']}  [{r['rule']}]")
    failed = [r["check"] for r in rows if r["passed"] is False]
    Path("results").mkdir(exist_ok=True)
    Path("results/phase1_gate.json").write_text(json.dumps(dict(passed=not failed, episodes=N, rows=rows), indent=1))
    print(f"\n{'GATE PASSED' if not failed else 'GATE FAILED: ' + '; '.join(failed)}  ({time.time() - start:.0f} s)")
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
