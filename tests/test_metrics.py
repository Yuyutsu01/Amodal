import numpy as np
import pytest

from permanence.corridor import CONTACT, CorridorTask
from permanence.metrics import position_gains


@pytest.fixture(scope="module", params=[8, 16])
def world(request):
    t = CorridorTask(4000, request.param, seed=0)
    path = t.xa_start[:, None] + 0.06 * np.cumsum(t.script, 1)
    xo = np.maximum(t.xo_start, path.max(1) + CONTACT)
    return t, xo, path[:, -1], np.random.default_rng(0).normal(0, 0.02, t.n)


def gains(world, decoded):
    t, xo, xa, noise = world
    return position_gains(decoded + noise, t.xo_start, t.xa_start, xo - t.xo_start, xa - t.xa_start)


def test_truth_scores_one_for_remembering_and_updating(world):
    g = gains(world, world[1])
    assert (g["seen"], g["gain"], g["body"]) == pytest.approx((1, 1, 0), abs=0.05)


def test_snapshot_remembers_but_does_not_update(world):
    g = gains(world, world[0].xo_start)
    assert (g["seen"], g["gain"], g["body"]) == pytest.approx((1, 0, 0), abs=0.05)


def test_guessing_one_spot_scores_zero(world):
    """The first version of this metric gave a constant guess a gain of 1.0 at k = 8."""
    g = gains(world, np.full(world[0].n, 0.5))
    assert (g["seen"], g["gain"], g["body"]) == pytest.approx((0, 0, 0), abs=0.05)


def test_tracking_only_the_body_scores_as_body(world):
    g = gains(world, world[2])
    assert (g["seen"], g["gain"], g["body"]) == pytest.approx((0, 0, 1), abs=0.05)
