"""The planner must solve both tasks given the truth, and fail with the wrong belief."""
import numpy as np
import pytest

from permanence.corridor import CorridorTask
from permanence.drawer import DrawerTask
from permanence.planner import cem
from permanence.policies import plan_corridor, plan_drawer


def test_cem_finds_a_known_optimum():
    goal = np.array([[0.5, -0.3], [-0.7, 0.2]])
    cost = lambda a: ((a.mean(2) - goal[:, None]) ** 2).sum(-1)
    plan = cem(cost, n=2, horizon=6, act_dim=2, rng=np.random.default_rng(0))
    assert plan.shape == (2, 6, 2)
    assert np.allclose(plan.mean(1), goal, atol=0.05)


def test_cem_respects_action_limits():
    plan = cem(lambda a: -a.sum((2, 3)), 1, 4, 2, np.random.default_rng(0))
    assert plan.max() <= 1 and plan.min() > 0.7


def test_drawer_planner_enters_the_cell_it_believes_in():
    task = DrawerTask(60, k=2, seed=0)
    right = plan_drawer(task, task.cell, np.random.default_rng(0))
    assert right.mean() >= 0.95
    task = DrawerTask(60, k=2, seed=0)
    assert plan_drawer(task, 1 - task.cell, np.random.default_rng(0)).mean() == 0


def by_type(belief):
    task = CorridorTask(120, k=16, seed=0)
    ok = plan_corridor(task, belief, np.random.default_rng(0))
    return ok[task.moved].mean(), ok[~task.moved].mean()


def test_corridor_oracle_succeeds_on_both_types():
    assert min(by_type("oracle")) >= 0.90


def test_corridor_snapshot_fails_only_when_the_object_moved():
    moved, still = by_type("snapshot")
    assert moved <= 0.05 and still >= 0.90


def test_corridor_body_tracking_fails_only_when_the_object_did_not_move():
    moved, still = by_type("body")
    assert moved >= 0.90 and still <= 0.05


def test_unknown_belief_is_rejected():
    with pytest.raises(ValueError):
        plan_corridor(CorridorTask(1, k=8, seed=0), "psychic", np.random.default_rng(0))
