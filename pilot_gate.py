"""Phase 2 gate. Reads runs/{ac,tracker}-<seed> and writes results/pilot_gate.json.

    py -3.11 pilot_gate.py --seeds 1000 1001

The gate asks whether the instruments work. It does not ask whether the JEPA remembers: that is
the research question, so the JEPA's scores are printed as information and never pass or fail.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from permanence.data import sample_batch
from permanence.models import EMBED, STATE, WorldModel, readout
from train import to_device

READOUT_LIMIT, ONE_STEP_LIMIT, GAIN_LIMIT = 0.015, 0.03, 0.9
REVEALS = (1, 2, 4, 8, 16, 28)


def load(run):
    saved = torch.load(f"{run}.pt", map_location="cuda", weights_only=True)
    model = WorldModel(saved["args"]["variant"]).cuda().eval()
    model.load_state_dict(saved["model"])
    heads = {"reveal": readout(EMBED).cuda(), "state": torch.nn.Linear(STATE, 4).cuda()}
    for name, head in heads.items():
        head.load_state_dict(saved["heads"][name])
    return model, heads, json.loads(Path(f"{run}.json").read_text())


@torch.no_grad()
def reveal_errors(model, head, reveal, n=2000):
    """Mean object error when the lid opens after `reveal` steps, on fresh random episodes.

    real:      reading the true revealed frame, the best the readout can do
    imagined:  reading the model's prediction of that frame
    """
    b = sample_batch(np.random.default_rng(500 + reveal), n, reveal)
    frames, index, action, _, truth = to_device(b, "cuda")
    z = model.encode(frames)[index]
    h = model.roll(z, action, torch.zeros(n, dtype=torch.bool, device="cuda"))[:, -1]
    seen = model.predict(h, torch.ones(n, dtype=torch.bool, device="cuda"))
    err = lambda e: (head(e.float()) - truth[:, -1])[:, 2:].norm(dim=1).cpu().numpy()
    real, imagined = err(z[:, -1]), err(seen)
    out = {}
    for name, m in (("A", ~b.corridor & ~b.uninformative), ("B", b.corridor)):
        out[name] = dict(real=round(float(real[m].mean()), 4), imagined=round(float(imagined[m].mean()), 4))
    return out


def pick(result, **want):
    return [r for r in result["scores"] if all(r.get(k) == v for k, v in want.items())]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[1000, 1001])
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="results/pilot_gate.json")
    a = p.parse_args()
    checks, info = [], []

    def check(name, value, rule, ok):
        checks.append(dict(check=name, value=value, rule=rule, passed=bool(ok)))
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {value}  [{rule}]")

    for seed in a.seeds:
        _, _, tracker = load(f"{a.runs}/tracker-{seed}")
        for k in (8, 12, 16):
            g = pick(tracker, task="B", k=k, regime="observed")[0]["gain"]
            check(f"tracker object gain, k={k}, seed {seed}", round(g, 3), f">= {GAIN_LIMIT}", g >= GAIN_LIMIT)
        acc = min(r["accuracy"] for r in pick(tracker, task="A", regime="observed", informative=True))
        check(f"tracker Task A accuracy, worst k, seed {seed}", round(acc, 3), ">= 0.95", acc >= 0.95)

        model, heads, ac = load(f"{a.runs}/ac-{seed}")
        worst = max(ac["visible_error"])
        check(f"readout error on real open frames, worst coordinate, seed {seed}", round(worst, 4),
              f"<= {READOUT_LIMIT}", worst <= READOUT_LIMIT)
        curve = {r: reveal_errors(model, heads["reveal"], r) for r in REVEALS}
        one = max(curve[1][t]["imagined"] for t in "AB")
        check(f"imagined reveal one step after the peek, object error, seed {seed}", one,
              f"<= {ONE_STEP_LIMIT}", one <= ONE_STEP_LIMIT)
        guess = pick(ac, task="A", informative=False, regime="observed", head="reveal")[0]["accuracy"]
        check(f"imagined reveal with nothing to remember, accuracy, seed {seed}", round(guess, 3),
              "0.5 +/- 0.052 (3.3 SE)", abs(guess - 0.5) <= 0.052)
        info.append(dict(seed=seed, reveal_curve=curve, final=ac["log"][-1], ac=ac["scores"], tracker=tracker["scores"]))

        print(f"\n  seed {seed}: object error when the lid opens after r steps (real / imagined)")
        for r, c in curve.items():
            print(f"    r={r:<3} A {c['A']['real']:.3f} / {c['A']['imagined']:.3f}    B {c['B']['real']:.3f} / {c['B']['imagined']:.3f}")
        print("  information only, JEPA scores in the observed regime")
        for r in pick(ac, regime="observed"):
            print("   ", {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items() if k != "regime"})
        print()

    failed = [c["check"] for c in checks if not c["passed"]]
    Path(a.out).parent.mkdir(exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(passed=not failed, checks=checks, information=info), indent=1))
    print("GATE PASSED" if not failed else "GATE FAILED: " + "; ".join(failed))
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
