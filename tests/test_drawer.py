"""Task A: two-cell drawer. Memory without any help from the agent's own position."""
import numpy as np
import pytest

from permanence.drawer import DrawerTask, move_agent

TOP, BOTTOM = 1, 0


def run_to_go(task):
    """Step through the peek and hold phases while asking for full-speed motion."""
    frames = [task.observe()]
    while not task.can_act:
        frames.append(task.step(np.ones((task.n, 2))))
    return np.stack(frames, 1)


def drive(task, y_dir, steps=12):
    for _ in range(steps):
        task.step(np.tile([1.0, y_dir], (task.n, 1)))


def test_object_is_visible_during_the_peek():
    a = DrawerTask(1, k=4, seed=0, cells=[TOP]).observe()
    b = DrawerTask(1, k=4, seed=0, cells=[BOTTOM]).observe()
    assert (a != b).any()


@pytest.mark.parametrize("k", [1, 8, 30])
def test_exactly_six_open_frames_then_k_closed_frames_before_acting(k):
    top = run_to_go(DrawerTask(1, k=k, seed=0, cells=[TOP]))
    bottom = run_to_go(DrawerTask(1, k=k, seed=0, cells=[BOTTOM]))
    differs = (top != bottom).any(axis=(0, 2, 3, 4))
    assert differs.tolist() == [True] * 6 + [False] * k


def test_closed_frames_match_for_both_cells_wherever_the_agent_goes():
    tasks = [DrawerTask(50, k=3, seed=1, cells=[c] * 50) for c in (TOP, BOTTOM)]
    for t in tasks:
        run_to_go(t)
    rng = np.random.default_rng(0)
    for _ in range(12):
        act = rng.uniform(-1, 1, (50, 2))
        f1, f2 = (t.step(act) for t in tasks)
        assert np.array_equal(f1, f2)


def test_agent_cannot_move_before_the_go_phase():
    task = DrawerTask(3, k=5, seed=0)
    start = task.agent.copy()
    run_to_go(task)
    assert np.array_equal(task.agent, start)
    assert not np.stack(task.applied_actions).any()


def test_uninformative_peek_never_shows_the_object():
    a = run_to_go(DrawerTask(1, k=4, seed=0, cells=[TOP], informative=False))
    b = run_to_go(DrawerTask(1, k=4, seed=0, cells=[BOTTOM], informative=False))
    assert np.array_equal(a, b)


def test_entering_the_object_cell_succeeds():
    task = DrawerTask(1, k=1, seed=0, cells=[TOP])
    run_to_go(task)
    drive(task, +1)
    assert task.choice[0] == TOP and task.success[0]


def test_first_cell_entered_is_final():
    task = DrawerTask(1, k=1, seed=0, cells=[BOTTOM])
    run_to_go(task)
    drive(task, +1, steps=8)
    assert task.choice[0] == TOP
    where = task.agent.copy()
    drive(task, -1, steps=4)
    assert task.choice[0] == TOP and not task.success[0]
    assert np.array_equal(task.agent, where)


def test_never_entering_a_cell_is_a_failure():
    task = DrawerTask(4, k=1, seed=0)
    run_to_go(task)
    for _ in range(12):
        task.step(np.zeros((4, 2)))
    assert task.done and not task.success.any() and (task.choice == -1).all()


def test_divider_is_impassable():
    rng = np.random.default_rng(0)
    p = np.tile([0.70, 0.75], (2000, 1))
    for _ in range(60):
        p = move_agent(p, rng.uniform(-1, 1, p.shape) + [0.5, -0.5])
        inside = p[:, 0] > 0.60
        assert (np.abs(p[inside, 1] - 0.5) >= 0.10 - 1e-9).all()


def test_actions_are_clipped_to_unit_speed():
    p = move_agent(np.array([[0.2, 0.5]]), np.array([[9.0, 0.0]]))
    assert p[0, 0] == pytest.approx(0.26)


def test_same_seed_replays_bitwise_and_cells_are_balanced():
    a, b = (run_to_go(DrawerTask(20, k=3, seed=7)) for _ in range(2))
    assert np.array_equal(a, b)
    assert abs(DrawerTask(20000, k=1, seed=3).cell.mean() - 0.5) < 0.015


def test_longest_episode_has_48_frames():
    task = DrawerTask(1, k=30, seed=0)
    n = run_to_go(task).shape[1]
    while not task.done:
        task.step(np.zeros((1, 2)))
        n += 1
    assert n == 48
