"""Run the planner with a chosen belief about the hidden object.

The planner uses the true dynamics, so any failure comes from the belief, not from the model.
"""
import numpy as np

from .corridor import ACT_STEPS, CONTACT, push
from .drawer import CELL_Y, OBJECT_X, move_agent
from .planner import cem


def _wait_for_control(task):
    while not task.can_act:
        task.step(np.zeros((task.n, 2)))


def _replan_to_the_end(task, act_dim, cost, rng, after_step=lambda action: None):
    """Replan at every step over the steps that remain."""
    steps_left, plan = ACT_STEPS, None
    while not task.done:
        init = None if plan is None else plan[:, 1:]
        plan = cem(cost, task.n, steps_left, act_dim, rng, init)
        action = np.zeros((task.n, 2))
        action[:, :act_dim] = plan[:, 0]
        task.step(action)
        after_step(action)
        steps_left -= 1
    return task.success


def plan_drawer(task, believed_cell, rng):
    """Go to where the object is believed to be. Returns success per episode."""
    _wait_for_control(task)
    target = np.stack([np.full(task.n, OBJECT_X), CELL_Y[believed_cell]], 1)[:, None]

    def cost(actions):
        p = np.repeat(task.agent[:, None], actions.shape[1], 1)
        for t in range(actions.shape[2]):
            p = move_agent(p, actions[:, :, t])
        return np.linalg.norm(p - target, axis=-1)

    return _replan_to_the_end(task, 2, cost, rng)


def plan_corridor(task, belief, rng):
    """Return to the object without shoving it. Returns success per episode.

    belief: "oracle" (true position), "snapshot" (where it was last seen) or
    "body" (just beyond the furthest point the agent reached).
    """
    if belief not in ("oracle", "snapshot", "body"):
        raise ValueError(f"unknown belief {belief!r}")
    _wait_for_control(task)
    before = {"oracle": task.xo, "snapshot": task.xo_start, "body": task.furthest + CONTACT}[belief].copy()
    state = [task.xa.copy(), before.copy()]

    def cost(actions):
        xa, xo = (np.repeat(s[:, None], actions.shape[1], 1) for s in state)
        for t in range(actions.shape[2]):
            xa, xo = push(xa, xo, actions[:, :, t, 0])
        return (xo - CONTACT - xa) + (xo - before[:, None])

    def track(action):
        state[:] = push(*state, action[:, 0])

    return _replan_to_the_end(task, 1, cost, rng, track)
