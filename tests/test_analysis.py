"""The preregistered rules, checked on made-up results whose answers are known."""
import json

import numpy as np
import pytest

from analysis import analyse, decide_h1, decide_h2, decide_h3, holm, interval, t_test
from freeze import check, manifest, signed

NEAR = np.array([-0.02, -0.01, 0.0, 0.01, 0.02])  # five seeds, little spread
WIDE = 20 * NEAR


@pytest.mark.parametrize("df,t", [(1, 12.706), (2, 4.303), (3, 3.182), (4, 2.776), (30, 2.042)])
def test_t_test_matches_published_tables(df, t):
    x = np.arange(df + 1.0)
    x = (x - x.mean()) / x.std(ddof=1) * np.sqrt(df + 1) + t  # a sample whose t statistic is t
    assert t_test(x, 0) == pytest.approx(0.05, abs=2e-4)
    mean, low, high = interval(x)
    assert mean == pytest.approx(t) and low == pytest.approx(0, abs=2e-3) and high == pytest.approx(2 * t, abs=2e-3)


def test_identical_seeds_do_not_break_the_test():
    assert t_test(np.ones(5), 0) == 0 and t_test(np.ones(5), 1) == 1
    assert interval(np.ones(5)) == (1, 1, 1)


def test_holm_matches_a_worked_example():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5, 0.9, 0.001]) == pytest.approx([1.0, 1.0, 0.003])


def test_h1_rules():
    assert decide_h1(0.95 + NEAR, 0.4 + 0 * NEAR)["rule"] == "meets"
    assert decide_h1(0.95 + NEAR, 0.9 + 0 * NEAR)["rule"] == "refuted"
    assert decide_h1(0.95 + WIDE, 0.75 + 0 * NEAR)["rule"] == "inconclusive"


def test_forgetting_takes_precedence_whatever_the_difference_says():
    for updating in (-0.5, 0.2):  # a difference above and below 0.2
        h = decide_h1(0.2 + NEAR, updating + 0 * NEAR)
        assert h["rule"] == "the model forgets" and h["p"] == 1


def test_h2_rules():
    same = np.zeros(5)
    assert decide_h2(0.9 + NEAR, same)["rule"] == "meets"
    assert decide_h2(0.1 + NEAR, same)["rule"] == "refuted"  # clearly above 0, but too small
    assert decide_h2(0.2 + WIDE, same)["rule"] == "inconclusive"
    assert decide_h2(-0.9 + NEAR, same)["rule"] == "inconclusive"
    failed = decide_h2(0.9 + NEAR, 0.3 + NEAR)
    assert failed["rule"] == "not interpreted" and failed["p"] == 1


def test_h3_rules():
    assert decide_h3(0.4 + NEAR, 0.3)["rule"] == "meets"
    assert decide_h3(0.1 + WIDE, 0.3)["rule"] == "inconclusive"
    assert decide_h3(-0.4 + NEAR, 0.3)["rule"] == "inconclusive"
    for rate in (0.04, 0.96):
        assert decide_h3(0.4 + NEAR, rate)["rule"] == "not testable"
    assert decide_h3(np.array([0.4, 0.4, np.nan, 0.4, 0.4]), 0.3)["rule"] == "not testable"


SEEDS = range(2000, 2005)


def write_runs(folder, updating=0.9, no_action=0.0, flagged=()):
    """Results files for five seeds, with the given object gain. The tracker's gain is 1."""
    for i, seed in enumerate(SEEDS):
        for v in ("ac", "no-action", "tracker"):
            head = "track" if v == "tracker" else "reveal"
            gain = {"ac": updating + NEAR[i], "no-action": no_action, "tracker": 1.0}[v]
            base = dict(regime="observed", head=head)
            scores = [dict(task="A", k=k, informative=True, accuracy=1.0, **base) for k in (1, 8, 16)]
            scores += [dict(task="A", k=8, informative=False, accuracy=0.5, **base)]
            scores += [dict(task="B", k=k, gain=gain, **base) for k in (8, 12, 16, 30)]
            scores += [dict(s, regime="imagined", accuracy=0, gain=9) for s in scores]  # must be ignored
            error = None if v == "tracker" else [0.02 if seed in flagged and v == "ac" else 0.005] * 4
            (folder / f"{v}-{seed}.json").write_text(json.dumps(dict(scores=scores, visible_error=error)))
    rng, models = np.random.default_rng(0), []
    for seed in SEEDS:
        episodes = []
        for k in (8, 12, 16, 30):
            gap = rng.exponential(0.02, 400)
            fail = rng.random(400) < 1 / (1 + np.exp(2 - 50 * gap))
            episodes.append(dict(k=k, success=(~fail).tolist(), gap_error=gap.tolist(), error=gap.tolist()))
        models.append(dict(run=f"ac-{seed}", episodes=episodes))
    (folder / "planning.json").write_text(json.dumps(dict(models=models)))
    return folder / "planning.json"


def test_the_whole_analysis_on_known_results(tmp_path):
    r = analyse(tmp_path, write_runs(tmp_path), SEEDS)["primary"]
    assert r["H1"]["verdict"] == "refuted" and r["H1"]["estimate"] == pytest.approx(0.1)
    assert r["H2"]["verdict"] == "supported" and r["H2"]["estimate"] == pytest.approx(0.9)
    assert r["H3"]["verdict"] == "supported" and r["H3"]["estimate"] == pytest.approx(0.5, abs=0.15)


def test_flagged_seeds_stay_in_the_primary_analysis(tmp_path):
    planning = write_runs(tmp_path)
    clean = analyse(tmp_path, planning, SEEDS)
    assert clean["flagged"] == [] and clean["without_flagged"] is None
    r = analyse(tmp_path, write_runs(tmp_path, flagged=(2001,)), SEEDS)
    assert r["flagged"] == [2001]
    assert r["primary"]["H1"]["seeds"] == 5 and r["without_flagged"]["H1"]["seeds"] == 4
    assert r["primary"] == clean["primary"]


def test_passing_the_interval_rule_is_not_enough_without_holm(tmp_path):
    """A result must survive both. Here H2's raw p is about 0.03 and its corrected p is above 0.05."""
    from analysis import verdicts
    x = 0.5 + np.array([-0.5, -0.2, 0, 0.3, 0.4])
    hyp = dict(H1=decide_h1(0.95 + WIDE, 0.75 + 0 * NEAR), H2=decide_h2(x, np.zeros(5)), H3=decide_h3(0.1 + WIDE, 0.3))
    assert hyp["H2"]["rule"] == "meets" and 0.0167 < hyp["H2"]["p"] < 0.05
    assert verdicts(hyp)["H2"]["verdict"] == "inconclusive"


def test_a_missing_seed_stops_the_analysis(tmp_path):
    planning = write_runs(tmp_path)
    (tmp_path / "ac-2003.json").unlink()
    with pytest.raises(FileNotFoundError):
        analyse(tmp_path, planning, SEEDS)


def test_freeze_notices_a_changed_file_but_not_line_endings(tmp_path):
    (tmp_path / "a.py").write_bytes(b"x = 1\ny = 2\n")
    frozen = manifest(tmp_path, ["a.py"])
    (tmp_path / "a.py").write_bytes(b"x = 1\r\ny = 2\r\n")
    assert check(frozen, tmp_path) == []
    (tmp_path / "a.py").write_bytes(b"x = 1\ny = 3\n")
    assert check(frozen, tmp_path) == ["a.py"]


def test_only_a_filled_in_sign_off_counts():
    assert not signed("Frozen by: ____________  Date and time: ____________")
    assert not signed("Frozen by: A. Person  Date and time: ____________")
    assert signed("Frozen by: A. Person  Date and time: 2 Jan 2027, 10:00")
