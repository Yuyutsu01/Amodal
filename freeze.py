"""Record what is frozen, and check that nothing has changed since.

    py -3.11 freeze.py write     records code hashes and evaluation episodes in frozen.json
    py -3.11 freeze.py check     compares the current files and episodes with frozen.json

Hashes are SHA-256 with line endings normalised, so a Windows and a Linux checkout agree.
"""
import hashlib
import json
import platform
import re
import sys
from pathlib import Path

import numpy as np

CODE = ["analysis.py", "planning_eval.py", "pilot_gate.py", "train.py", "run_main.py", "freeze.py",
        *sorted(p.as_posix() for p in Path("permanence").glob("*.py"))]
TRAIN = dict(steps=16000, batch=128, lr=5e-4, reg=10.0, reveal_weight=5.0)
MAIN_SEEDS = (2000, 2001, 2002, 2003, 2004)
DRAWER_KS, CORRIDOR_KS = (1, 4, 8, 16, 30), (8, 12, 16, 30)
PROBE, PLANNING = dict(seed=10_000, episodes=1000), dict(seed=20_000, episodes=200)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def manifest(root, files):
    return {f: digest(Path(root) / f) for f in files}


def check(frozen, root="."):
    """Names of files that are missing or differ from the frozen hashes."""
    return [f for f, h in frozen.items() if not (Path(root) / f).exists() or digest(Path(root) / f) != h]


def signed(text):
    """True if both the name and the date on the sign-off line are filled in."""
    m = re.search(r"^Frozen by:(.*?)Date and time:(.*)$", text, re.M)
    return bool(m) and all(re.search(r"\w", part.replace("_", "")) for part in m.groups())


def _hash(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.round(np.asarray(a, float), 9).tobytes())
    return h.hexdigest()


def episodes():
    """Hashes of the evaluation episodes, and of the first training batch for each main seed."""
    from permanence.corridor import CorridorTask
    from permanence.data import sample_batch, sample_reveal
    from permanence.drawer import DrawerTask
    out = {}
    for name, c in (("probe", PROBE), ("planning", PLANNING)):
        for k in DRAWER_KS:
            out[f"{name} A k={k}"] = _hash(DrawerTask(c["episodes"], k, c["seed"] + k).cell)
        for k in CORRIDOR_KS:
            t = CorridorTask(c["episodes"], k, c["seed"] + k)
            out[f"{name} B k={k}"] = _hash(t.xa_start, t.xo_start, t.moved, t.script)
    for s in MAIN_SEEDS:
        rng = np.random.default_rng(s)
        b = sample_batch(rng, TRAIN["batch"], sample_reveal(rng))
        out[f"training seed {s}, first batch"] = _hash(b.agent, b.obj, b.action, b.closed)
    return out


def main():
    path = Path("frozen.json")
    if sys.argv[1:] == ["write"]:
        import torch
        path.write_text(json.dumps(dict(
            code=manifest(".", CODE), training=TRAIN, main_seeds=MAIN_SEEDS, probe=PROBE, planning=PLANNING,
            drawer_ks=DRAWER_KS, corridor_ks=CORRIDOR_KS, episodes=episodes(),
            versions=dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__)), indent=1) + "\n")
        print("frozen.json", digest(path))
        return 0
    frozen = json.loads(path.read_text())
    now = episodes()
    changed = check(frozen["code"]) + [e for e, h in frozen["episodes"].items() if now.get(e) != h]
    print("CHANGED: " + ", ".join(changed) if changed else "nothing has changed since the freeze")
    return int(bool(changed))


if __name__ == "__main__":
    sys.exit(main())
