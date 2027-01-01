"""Run the preregistered main experiment: 30 models, then planning, then the analysis.

    py -3.11 run_main.py

Refuses to start unless PREREGISTRATION.md is signed and the frozen files are unchanged. Safe to
stop and start again: finished models are kept. Nothing is analysed until every run is done.
"""
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

from freeze import MAIN_SEEDS, check, digest, episodes, signed
from permanence.models import VARIANTS

PLANNERS = ("ac", "reconstruction", "tracker")


def ready():
    """Reasons not to start, if any."""
    if not signed(Path("PREREGISTRATION.md").read_text(encoding="utf-8")):
        return ["PREREGISTRATION.md is not signed"]
    if not Path("frozen.json").exists():
        return ["frozen.json is missing"]
    frozen, now = json.loads(Path("frozen.json").read_text()), episodes()
    return [f"{f} has changed since the freeze" for f in
            check(frozen["code"]) + [e for e, h in frozen["episodes"].items() if now.get(e) != h]]


def finite(result):
    return all(math.isfinite(v) for entry in result["log"] for v in entry.values())


def run(*args, log):
    with open(log, "w", encoding="utf-8") as f:
        return subprocess.run([sys.executable, *map(str, args)], stdout=f, stderr=subprocess.STDOUT).returncode


def train_all(out, seeds, extra=()):
    """Train every missing model, one seed at a time. A crash or a non-finite loss is rerun once."""
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(v, s) for s in seeds for v in VARIANTS]
    for i, (v, s) in enumerate(jobs, 1):
        name, reruns = out / f"{v}-{s}", out / "reruns.txt"
        for attempt in (1, 2):
            if Path(f"{name}.json").exists():
                break
            start = time.time()
            code = run("train.py", "--variant", v, "--seed", s, "--out", out, *extra, log=f"{name}.log")
            saved = Path(f"{name}.json")
            if code == 0 and finite(json.loads(saved.read_text())):
                print(f"{time.strftime('%H:%M')}  {i}/{len(jobs)}  {v}-{s} done in {(time.time() - start) / 60:.0f} min", flush=True)
                break
            saved.unlink(missing_ok=True)
            with open(reruns, "a") as f:
                f.write(f"{v}-{s} attempt {attempt}: exit code {code}, crashed or non-finite loss\n")
            print(f"{v}-{s} failed on attempt {attempt}; see {name}.log", flush=True)
        else:
            sys.exit(f"{v}-{s} failed twice, stopping")


def plan_all(runs, seeds, out, episodes_each):
    """Planning for the models that can plan, three processes at a time, merged into one file."""
    parts = [out.with_name(f"{out.stem}_{v}.json") for v in PLANNERS]
    jobs = [subprocess.Popen([sys.executable, "planning_eval.py", *(f"{v}-{s}" for s in seeds), "--runs", str(runs),
                              "--episodes", str(episodes_each), "--out", str(p)], stdout=subprocess.DEVNULL)
            for v, p in zip(PLANNERS, parts)]
    if any([j.wait() for j in jobs]):
        sys.exit("planning failed")
    loaded = [json.loads(p.read_text()) for p in parts]
    out.write_text(json.dumps(dict(loaded[0], models=[m for d in loaded for m in d["models"]]), indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true", help="only say whether the run may start")
    a = p.parse_args()
    problems = ready()
    if problems:
        sys.exit("Not starting: " + "; ".join(problems))
    if a.check:
        return print("Ready to start")
    out = Path("runs/main")
    out.mkdir(parents=True, exist_ok=True)
    begun = out / "started.json"
    now = dict(preregistration=digest("PREREGISTRATION.md"), frozen=digest("frozen.json"))
    if begun.exists() and {k: v for k, v in json.loads(begun.read_text()).items() if k != "time"} != now:
        sys.exit("Not starting: the preregistration or frozen.json changed after the main runs began")
    if not begun.exists():
        begun.write_text(json.dumps(dict(time=time.strftime("%Y-%m-%d %H:%M"), **now)))
    train_all(out, MAIN_SEEDS)
    plan_all(out, MAIN_SEEDS, Path("results/main_planning.json"), 200)
    return subprocess.run([sys.executable, "analysis.py"]).returncode


if __name__ == "__main__":
    sys.exit(main())
