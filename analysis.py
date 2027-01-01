"""Apply the preregistered decision rules to the main runs.

    py -3.11 analysis.py

Reads runs/main and results/main_planning.json. Writes results/main_analysis.json. The rules are
stated in PREREGISTRATION.md; change neither without listing it there under Deviations.
"""
import json
from pathlib import Path

import numpy as np

from permanence.metrics import failure_slope

SEEDS, GAIN_KS, H3_KS = (2000, 2001, 2002, 2003, 2004), (8, 16), (8, 12, 16)
H1_MARGIN, FORGETS, H2_MARGIN, CONTROL_MARGIN = 0.2, 0.25, 0.15, 0.10
READOUT_LIMIT, ALPHA = 0.015, 0.05


def _tail(t, df):
    """Two-sided p-value of Student's t, by substituting t = sqrt(df) tan(angle)."""
    def area(low):
        edges = np.linspace(low, np.pi / 2, 20_001)
        return (np.cos((edges[1:] + edges[:-1]) / 2) ** (df - 1)).sum() * (edges[1] - edges[0])
    return float(area(np.arctan(abs(t) / np.sqrt(df))) / area(0))


def _spread(x):
    """Standard error, with rounding noise between identical seeds treated as zero."""
    se = x.std(ddof=1) / np.sqrt(len(x))
    return se if se > 1e-12 else 0.0


def t_test(x, target):
    """Two-sided one-sample t-test of the mean against target."""
    x = np.asarray(x, float)
    distance, se = x.mean() - target, _spread(x)
    if se == 0:
        return 1.0 if abs(distance) < 1e-9 else 0.0
    return _tail(distance / se, len(x) - 1)


def interval(x):
    """Mean and 95% t-interval."""
    x = np.asarray(x, float)
    low, high = 0.0, 1000.0
    for _ in range(60):
        mid = (low + high) / 2
        low, high = (mid, high) if _tail(mid, len(x) - 1) > ALPHA else (low, mid)
    half = high * _spread(x)
    return float(x.mean()), float(x.mean() - half), float(x.mean() + half)


def holm(p):
    """Holm-adjusted p-values, in the order given."""
    p = np.asarray(p, float)
    order, out, largest = np.argsort(p), np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        largest = max(largest, min(1.0, (len(p) - rank) * p[i]))
        out[i] = largest
    return out.tolist()


def _decision(x, target, rule=None):
    mean, low, high = interval(x)
    return dict(estimate=mean, low=low, high=high, seeds=len(x), rule=rule, p=t_test(x, target))


def decide_h1(remembering, updating):
    """Remembering exceeds updating. The forgetting rule comes first."""
    d = _decision(np.asarray(remembering) - updating, H1_MARGIN)
    d["remembering"] = interval(remembering)
    if d["remembering"][1] <= FORGETS:
        d.update(rule="the model forgets", p=1.0)
    else:
        d["rule"] = "meets" if d["low"] > H1_MARGIN else "refuted" if d["high"] < H1_MARGIN else "inconclusive"
    return d


def decide_h2(gain_difference, accuracy_difference):
    """Actions help updating, not remembering. Both inputs are AC minus no-action, paired by seed."""
    d = _decision(gain_difference, 0)
    d["control"] = interval(accuracy_difference)
    if not -CONTROL_MARGIN <= d["control"][1] <= d["control"][2] <= CONTROL_MARGIN:
        d.update(rule="not interpreted", p=1.0)
    elif d["estimate"] >= H2_MARGIN and d["low"] > 0:
        d["rule"] = "meets"
    else:
        d["rule"] = "refuted" if -H2_MARGIN < d["low"] and d["high"] < H2_MARGIN else "inconclusive"
    return d


def decide_h3(slopes, failure_rate):
    """A larger gap error goes with more planning failures."""
    if not 0.05 <= failure_rate <= 0.95 or np.isnan(slopes).any():
        return dict(seeds=len(slopes), rule="not testable", p=1.0, failure_rate=failure_rate)
    d = _decision(slopes, 0)
    d.update(rule="meets" if d["low"] > 0 else "inconclusive", failure_rate=failure_rate)
    return d


def verdicts(decisions):
    """Supported needs both the interval rule and a Holm-corrected p below 0.05."""
    for d, p in zip(decisions.values(), holm([d["p"] for d in decisions.values()])):
        d["p_holm"] = p
        d["verdict"] = d["rule"] if d["rule"] != "meets" else "supported" if p < ALPHA else "inconclusive"
    return decisions


def _by_k(result, task, field, ks, head):
    """One score per k: observed regime, informative peeks."""
    return np.array([next(s[field] for s in result["scores"] if s["task"] == task and s["k"] == k and s["head"] == head
                          and s["regime"] == "observed" and s.get("informative", True)) for k in ks])


def analyse(runs, planning, seeds=SEEDS):
    runs, seeds = Path(runs), list(seeds)
    load = {v: {s: json.loads((runs / f"{v}-{s}.json").read_text()) for s in seeds} for v in ("ac", "no-action", "tracker")}
    plans = {m["run"]: m["episodes"] for m in json.loads(Path(planning).read_text())["models"]}
    plans = {s: [e for e in plans[f"ac-{s}"] if e["k"] in H3_KS] for s in seeds}

    accuracy = lambda v, s, head="reveal": _by_k(load[v][s], "A", "accuracy", GAIN_KS, head)
    gain = lambda v, s, head="reveal": _by_k(load[v][s], "B", "gain", GAIN_KS, head)
    rescale = lambda a: (a - 0.5) / 0.5
    best_memory = np.mean([rescale(accuracy("tracker", s, "track")) for s in seeds], 0)
    best_gain = np.mean([gain("tracker", s, "track") for s in seeds], 0)

    def decide(use):
        join = lambda s, name: np.concatenate([e[name] for e in plans[s]])
        failed = {s: ~join(s, "success").astype(bool) for s in use}
        k = {s: np.concatenate([[e["k"]] * len(e["success"]) for e in plans[s]]) for s in use}
        slopes = np.array([failure_slope(failed[s], join(s, "gap_error"), k[s]) for s in use])
        out = dict(
            H1=decide_h1(np.array([(rescale(accuracy("ac", s)) / best_memory).mean() for s in use]),
                         np.array([(gain("ac", s) / best_gain).mean() for s in use])),
            H2=decide_h2(np.array([(gain("ac", s) - gain("no-action", s)).mean() for s in use]),
                         np.array([(accuracy("ac", s) - accuracy("no-action", s)).mean() for s in use])),
            H3=decide_h3(slopes, float(np.concatenate(list(failed.values())).mean())))
        out["H3"]["object_slopes"] = [failure_slope(failed[s], join(s, "error"), k[s]) for s in use]
        return verdicts(out)

    flagged = [s for s in seeds if max(max(load[v][s]["visible_error"]) for v in ("ac", "no-action")) > READOUT_LIMIT]
    kept = [s for s in seeds if s not in flagged]
    return dict(seeds=seeds, flagged=flagged, primary=decide(seeds),
                without_flagged=decide(kept) if flagged and len(kept) >= 2 else None)


def main():
    r = analyse("runs/main", "results/main_planning.json")
    Path("results/main_analysis.json").write_text(json.dumps(r, indent=1))
    for name in ("primary", "without_flagged"):
        for h, d in (r[name] or {}).items():
            print(name, h, d["verdict"].upper(), {k: round(v, 4) for k, v in d.items() if isinstance(v, float)})
    print("flagged seeds:", r["flagged"] or "none")


if __name__ == "__main__":
    main()
