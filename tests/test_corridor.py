"""Task B: push, retreat, return. Memory that must be updated by the agent's own actions."""
import numpy as np
import pytest

from permanence.corridor import CONTACT, TOL, CorridorTask, push

KS = (8, 12, 16, 30)


def run_script(task):
    frames = [task.observe()]
    while not task.can_act:
        frames.append(task.step(np.ones((task.n, 2))))
    return np.stack(frames, 1)


def test_pushing_moves_the_object_and_retreating_leaves_it():
    xa, xo = push(np.array([0.30]), np.array([0.42]), np.array([1.0]))
    assert xa[0] == pytest.approx(0.36) and xo[0] == pytest.approx(0.36 + CONTACT)
    xa, xo2 = push(xa, xo, np.array([-1.0]))
    assert xa[0] == pytest.approx(0.30) and xo2[0] == xo[0]


@pytest.mark.parametrize("k", KS)
def test_every_closed_frame_is_the_same_image(k):
    frames = run_script(CorridorTask(100, k=k, seed=0))
    assert frames.shape[1] == 6 + k
    closed = frames[:, 6:]
    assert (closed == closed[0, 0]).all()
    assert (frames[:, :6] == frames[:, :1]).all()


def test_return_phase_shows_nothing():
    task = CorridorTask(50, k=8, seed=0)
    closed = run_script(task)[0, -1]
    rng = np.random.default_rng(0)
    while not task.done:
        assert (task.step(rng.uniform(-1, 1, (50, 2))) == closed).all()


def test_peek_and_reveal_show_both_agent_and_object():
    task = CorridorTask(200, k=16, seed=0)
    assert len(np.unique(task.observe().reshape(200, -1), axis=0)) > 150
    run_script(task)
    assert len(np.unique(task.reveal().reshape(200, -1), axis=0)) > 150


@pytest.mark.parametrize("k", KS)
def test_half_the_episodes_move_the_object_and_types_are_separated(k):
    task = CorridorTask(4000, k=k, seed=1)
    run_script(task)
    travel = task.xo - task.xo_start
    assert task.moved.mean() == pytest.approx(0.5, abs=0.03)
    assert (travel[task.moved] >= 2 * TOL - 1e-9).all()
    assert (travel[~task.moved] == 0).all()
    # stopped clearly short of the object, and always retreated afterwards
    assert (task.xo_start - CONTACT - task.furthest)[~task.moved].min() >= 2 * TOL - 1e-9
    assert (task.furthest - task.xa).min() >= 2 * TOL - 1e-9


@pytest.mark.parametrize("k", KS)
def test_scripted_actions_reproduce_the_true_state(k):
    task = CorridorTask(500, k=k, seed=2)
    xa, xo = task.xa.copy(), task.xo.copy()
    run_script(task)
    for a in task.applied_actions:
        assert np.abs(a).max() <= 1 and (a[:, 1] == 0).all()
        xa, xo = push(xa, xo, a[:, 0])
    assert np.allclose(xa, task.xa) and np.allclose(xo, task.xo)


def finish(task, target):
    while not task.done:
        a = np.clip((target - task.xa) / 0.06, -1, 1)
        task.step(np.stack([a, np.zeros_like(a)], 1))
    return task.success


def test_returning_to_contact_succeeds():
    task = CorridorTask(500, k=16, seed=3)
    run_script(task)
    assert finish(task, task.xo - CONTACT).all()


def test_stopping_short_fails():
    task = CorridorTask(500, k=16, seed=3)
    run_script(task)
    assert not finish(task, task.xo - CONTACT - 1.5 * TOL).any()


def test_shoving_the_object_fails_even_after_backing_off():
    task = CorridorTask(500, k=8, seed=3)
    run_script(task)
    first = task.xo.copy()
    for _ in range(11):
        task.step(np.tile([1.0, 0.0], (500, 1)))
    task.step(np.tile([-0.1, 0.0], (500, 1)))
    shoved = task.xo - first > TOL
    assert shoved.mean() > 0.9 and not task.success[shoved].any()


def test_same_seed_replays_bitwise():
    a, b = CorridorTask(50, k=12, seed=9), CorridorTask(50, k=12, seed=9)
    assert np.array_equal(run_script(a), run_script(b)) and np.array_equal(a.xo, b.xo)


def test_too_few_hidden_steps_is_rejected():
    with pytest.raises(ValueError):
        CorridorTask(1, k=4, seed=0)
