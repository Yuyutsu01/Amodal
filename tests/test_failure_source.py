"""Planning from a stated belief with the true physics must succeed or fail as that belief deserves."""
import numpy as np

from failure_source import plan_from_belief
from permanence.corridor import CONTACT, CorridorTask


def outcome(belief):
    task = CorridorTask(100, k=12, seed=0)
    twin = CorridorTask(100, k=12, seed=0)
    while not twin.can_act:
        twin.step(np.zeros((twin.n, 2)))
    ok = plan_from_belief(task, *belief(twin), np.random.default_rng(0))
    return ok[twin.moved].mean(), ok[~twin.moved].mean()


def test_the_truth_succeeds_everywhere():
    assert min(outcome(lambda t: (t.xa, t.xo))) >= 0.95


def test_a_snapshot_fails_only_on_moved_objects():
    moved, still = outcome(lambda t: (t.xa, t.xo_start))
    assert moved <= 0.05 and still >= 0.95


def test_shifting_agent_and_object_together_does_no_harm():
    """Only the gap matters, which is why H3 uses it."""
    assert min(outcome(lambda t: (t.xa + 0.05, t.xo + 0.05))) >= 0.95


def test_misplacing_only_the_agent_causes_failure():
    # Not zero: a plan that happens to drift into the left wall gets its position corrected for free.
    assert max(outcome(lambda t: (t.xa + 0.06, t.xo))) <= 0.15


def test_an_impossible_overlap_is_read_as_touching():
    ok = plan_from_belief(CorridorTask(20, 8, 0), np.full(20, 0.5), np.full(20, 0.5 + CONTACT / 2), np.random.default_rng(0))
    assert ok.shape == (20,)
